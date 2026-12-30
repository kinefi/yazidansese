import os

import gradio as gr

from app.config import CACHE_JOBS_DIR, MAX_CACHE_SIZE_MB, MAX_FILE_SIZE_MB
from app.constants import SUPPORTED_DOCUMENT_EXTENSIONS
from app.document_processing import DocumentProcessingError, extract_sections_from_file
from app.engines import DEFAULT_ENGINE, ENGINES, EdgeEngine, load_engine
from app.health_check import run_health_check
from app.jobs import build_zip, job_directory, merge_mp3, prune_jobs, run_job, run_timed_job
from app.logger import logger
from app.sections import Section, finalize_sections, sections_from_plain_text

# Rough speaking rate used only for the on-screen estimate.
CHARS_PER_MINUTE = 850


def _duration(chars: int) -> str:
    minutes = max(1, round(chars / CHARS_PER_MINUTE))
    hours, minutes = divmod(minutes, 60)
    return f"{hours} sa {minutes} dk" if hours else f"{minutes} dk"


def _choices(sections: list[Section]) -> list[tuple[str, int]]:
    return [
        (f"{i + 1}. {s.title} — {len(s.text):,} karakter, ~{_duration(len(s.text))}", i)
        for i, s in enumerate(sections)
    ]


def _summary(sections: list[Section]) -> str:
    total = sum(len(s.text) for s in sections)
    return f"📄 **{len(sections)} bölüm**, {total:,} karakter, yaklaşık **{_duration(total)}** ses."


def _section_list(sections: list[Section]):
    return gr.update(choices=_choices(sections), value=list(range(len(sections))), visible=bool(sections))


def load_document_for_gradio(file_path: str | None):
    """Reads the uploaded document and lists its sections."""
    if not file_path:
        return [], _section_list([]), ""
    try:
        sections = extract_sections_from_file(file_path, max_file_size_mb=MAX_FILE_SIZE_MB)
    except DocumentProcessingError as exc:
        raise gr.Error(str(exc)) from exc
    return sections, _section_list(sections), _summary(sections)


def select_all_for_gradio(sections: list[Section]):
    return gr.update(value=list(range(len(sections))))


def merge_for_gradio(files: list[str] | None):
    """Joins the finished MP3 files into a single download."""
    if not files:
        raise gr.Error("Birleştirilecek MP3 yok. Önce 'Sentezle' ile üretin.")
    try:
        return merge_mp3([str(f) for f in files], CACHE_JOBS_DIR)
    except Exception as exc:
        logger.exception("Merging failed.")
        raise gr.Error(f"Birleştirme başarısız: {exc}") from exc


def voices_for_gradio(engine_name: str):
    voices = list(ENGINES[engine_name].voices.items())
    default = getattr(ENGINES[engine_name], "default_voice", voices[0][1])
    return gr.update(choices=voices, value=default), gr.update(visible=engine_name == "edge")


def split_mode_for_gradio(mode: str):
    return gr.update(visible=mode == "duration")


def synthesize_for_gradio(
    sections: list[Section],
    selected: list[int],
    text: str,
    normalize: bool,
    has_file,
    engine_name: str,
    voice: str,
    speed: float,
    split_mode: str,
    minutes: float,
):
    """
    Yields (latest_mp3, finished_files, zip_file, status) while working.
    Every finished section is downloadable right away.
    """
    if has_file:
        if not sections or not selected:
            raise gr.Error("Seslendirilecek en az bir bölüm seçin.")
        selected = sorted(selected)
    else:
        if not text or not text.strip():
            raise gr.Error("Lütfen metin girin veya bir dosya yükleyin.")
        sections = finalize_sections(sections_from_plain_text(text))
        selected = list(range(len(sections)))

    yield None, None, None, "⏳ Model hazırlanıyor..."
    try:
        engine = load_engine(engine_name)
        variant = f"{engine_name}:{voice}"
        if engine_name == "edge":
            engine = EdgeEngine(int(speed))  # Per request, so one user's speed does not affect another's.
            variant += f":{engine.speed}"
    except Exception as e:
        logger.exception("Engine %s could not be loaded.", engine_name)
        raise gr.Error(f"Model yüklenemedi: {e}") from e

    timed = split_mode == "duration"
    if timed:
        variant += f":{int(minutes)}dk:{selected}"
    directory = job_directory(CACHE_JOBS_DIR, sections, variant, normalize)
    prune_jobs(CACHE_JOBS_DIR, MAX_CACHE_SIZE_MB, keep=directory)

    files: list[str] = []
    shown = 0
    progress = None
    try:
        if timed:
            job = run_timed_job(sections, selected, directory, engine, voice, normalize, int(minutes))
        else:
            job = run_job(sections, selected, directory, engine, voice, normalize)
        for progress in job:
            if timed:
                percent = 100 * progress.chunk // max(1, progress.chunk_count)
                status = f"⏳ MP3 {progress.section_index + 1} hazırlanıyor, metnin %{percent} kadarı okundu."
            else:
                status = (
                    f"⏳ Bölüm {progress.section_index + 1}/{progress.section_count}: **{progress.title}** "
                    f"(parça {progress.chunk}/{progress.chunk_count})"
                )
            if len(progress.files) > shown:
                shown = len(progress.files)
                files = progress.files
                yield files[-1], files, gr.skip(), status
            else:
                yield gr.skip(), gr.skip(), gr.skip(), status
    except Exception as exc:
        logger.exception("Synthesis failed.")
        raise gr.Error(
            f"Üretim durdu: {exc} Biten bölümler saklandı; 'Sentezle' ile kaldığınız yerden devam edebilirsiniz."
        ) from exc

    if not files:
        raise gr.Error("Seslendirilecek metin bulunamadı.")

    zip_path = build_zip(files, directory) if len(files) > 1 else None
    status = f"✅ {len(files)} MP3 hazır."
    if progress and progress.reused:
        status += f" {progress.reused} tanesi daha önce üretilmişti."
    if progress and progress.skipped:
        status += f" Okunacak metni olmayan {progress.skipped} bölüm atlandı."
    yield gr.skip(), files, zip_path, status


def render_interface(initial_loaded_model_id: str | None = None):
    """Renders the Gradio interface."""
    extensions = ", ".join(e.lstrip(".").upper() for e in SUPPORTED_DOCUMENT_EXTENSIONS)
    with gr.Blocks(title="Yazıdan Sese TTS — Türkçe Metin Okuma") as demo:
        gr.Markdown("# 🔊 Yazıdan Sese TTS — Türkçe Metin Okuma")
        gr.Markdown(
            f"Türkçe metin yazabilir veya **{extensions}** dosyası yükleyebilirsiniz. "
            "Büyük belgeler bölüm bölüm ayrı MP3 dosyalarına dönüştürülür."
        )

        with gr.Tab("Metin / Dosya Sentezi"):
            sections_state = gr.State([])
            with gr.Row(equal_height=False):
                with gr.Column(scale=1):
                    default_voices = list(ENGINES[DEFAULT_ENGINE].voices.items())
                    with gr.Row():
                        engine_dropdown = gr.Dropdown(
                            label="Seslendirme motoru",
                            choices=[(engine.label, name) for name, engine in ENGINES.items()],
                            value=DEFAULT_ENGINE,
                            info="Edge TTS seçilirse metin Microsoft'a gönderilir.",
                        )
                        voice_dropdown = gr.Dropdown(label="Ses", choices=default_voices, value=default_voices[0][1])
                    speed_slider = gr.Slider(
                        label="Konuşma hızı (%)",
                        minimum=-20,
                        maximum=30,
                        step=1,
                        value=EdgeEngine.default_speed,
                        visible=DEFAULT_ENGINE == "edge",
                    )
                    normalize_checkbox = gr.Checkbox(
                        label="Metin Normalizasyonu",
                        value=True,
                        info="Sayıları yazıya çevirir ve kısaltmaları açar.",
                    )
                    split_radio = gr.Radio(
                        label="MP3'ler nasıl ayrılsın?",
                        choices=[("Bölümlere göre", "section"), ("Süreye göre", "duration")],
                        value="section",
                    )
                    minutes_slider = gr.Slider(
                        label="Her MP3 yaklaşık kaç dakika olsun?",
                        minimum=1,
                        maximum=60,
                        step=1,
                        value=10,
                        visible=False,
                    )
                    file_input = gr.File(
                        label=f"Dosya Yükle: {extensions} (Maks. {MAX_FILE_SIZE_MB} MB)",
                        file_types=list(SUPPORTED_DOCUMENT_EXTENSIONS),
                        file_count="single",
                        type="filepath",
                    )
                    file_status = gr.Markdown("")
                    section_list = gr.CheckboxGroup(label="Bölümler", choices=[], visible=False)
                    with gr.Row(visible=False) as selection_row:
                        select_all_button = gr.Button("Hepsini seç", size="sm")
                        select_none_button = gr.Button("Hepsini kaldır", size="sm")
                    text_input = gr.Textbox(
                        label="Metin (Türkçe)",
                        lines=10,
                        max_lines=20,
                        placeholder="Dosya yüklemediyseniz buraya Türkçe metin yazın veya yapıştırın.",
                    )
                    with gr.Row():
                        synthesize_button = gr.Button("Sentezle", variant="primary")
                        stop_button = gr.Button("Durdur", variant="stop")
                        clear_button = gr.ClearButton(value="Temizle")

                with gr.Column(scale=1):
                    status = gr.Markdown("")
                    audio_output = gr.Audio(label="Son biten MP3", type="filepath")
                    files_output = gr.File(label="Biten MP3'ler", file_count="multiple", interactive=False)
                    zip_output = gr.File(label="Tümünü indir (ZIP)", interactive=False)
                    merge_button = gr.Button("Biten MP3'leri tek dosyada birleştir")
                    merged_output = gr.File(label="Birleştirilmiş MP3", interactive=False)

            # An uploaded file takes precedence, so the text box is hidden while one is loaded.
            loaded = file_input.upload(
                load_document_for_gradio,
                inputs=[file_input],
                outputs=[sections_state, section_list, file_status],
            )
            loaded.success(lambda: gr.update(visible=False), outputs=[text_input])
            file_input.clear(
                lambda: ([], _section_list([]), "", gr.update(visible=True)),
                outputs=[sections_state, section_list, file_status, text_input],
            )
            sections_state.change(
                lambda sections: gr.update(visible=bool(sections)), inputs=[sections_state], outputs=[selection_row]
            )
            select_all_button.click(select_all_for_gradio, inputs=[sections_state], outputs=[section_list])
            select_none_button.click(lambda: gr.update(value=[]), outputs=[section_list])
            merge_button.click(merge_for_gradio, inputs=[files_output], outputs=[merged_output])
            engine_dropdown.change(voices_for_gradio, inputs=[engine_dropdown], outputs=[voice_dropdown, speed_slider])
            split_radio.change(split_mode_for_gradio, inputs=[split_radio], outputs=[minutes_slider])
            synthesize_button.click(lambda: None, outputs=[merged_output])
            synthesis = synthesize_button.click(
                synthesize_for_gradio,
                inputs=[
                    sections_state,
                    section_list,
                    text_input,
                    normalize_checkbox,
                    file_input,
                    engine_dropdown,
                    voice_dropdown,
                    speed_slider,
                    split_radio,
                    minutes_slider,
                ],
                outputs=[audio_output, files_output, zip_output, status],
            )
            stop_button.click(
                lambda: "⏹️ Durduruldu. 'Sentezle' ile kaldığınız yerden devam edebilirsiniz.",
                outputs=[status],
                cancels=[synthesis],
            )
            clear_button.add(
                [file_input, text_input, audio_output, files_output, zip_output, merged_output, status, file_status]
            )
            clear_button.click(
                lambda: ([], _section_list([]), gr.update(visible=True)),
                outputs=[sections_state, section_list, text_input],
                cancels=[synthesis],
            )

        with gr.Tab("Sistem Durumu"):
            gr.Markdown("Uygulamanın ve sistem kaynaklarının durumunu kontrol edin.")
            health_check_button = gr.Button("Durum Kontrolü Yap")
            health_check_output = gr.Markdown()
            health_check_button.click(run_health_check, outputs=health_check_output)
        os.makedirs(CACHE_JOBS_DIR, exist_ok=True)
        return demo
