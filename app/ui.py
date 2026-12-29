import hashlib
import html
import os
import shutil  # For copying files
import tempfile

import gradio as gr
import numpy as np
from pydub import AudioSegment

from app.audio_effects import create_audio_segment_from_numpy
from app.audio_synthesis import synthesize_chunks
from app.cache_management import clear_oldest_cache_files
from app.config import CACHE_AUDIO_DIR, MAX_CACHE_SIZE_MB, MAX_CHARS, MAX_FILE_SIZE_MB, MODEL_ID
from app.constants import SUPPORTED_DOCUMENT_EXTENSIONS
from app.document_processing import DocumentProcessingError, extract_text_from_file
from app.health_check import run_health_check
from app.logger import logger
from app.model_service import load_model
from app.text_processing import chunk_text, clean_text


def load_document_for_gradio(file_path: str | None) -> tuple[str, str, str]:
    """Extracts text from an uploaded PDF/DOCX file and populates the Gradio inputs."""
    if not file_path:
        return "", update_char_count(""), ""

    try:
        extracted = extract_text_from_file(file_path, max_chars=MAX_CHARS, max_file_size_mb=MAX_FILE_SIZE_MB)
    except DocumentProcessingError as exc:
        raise gr.Error(str(exc)) from exc

    safe_filename = html.escape(extracted.filename)
    if extracted.truncated:
        status_message = (
            f"<p style='color: #b45309;'>⚠️ <strong>{safe_filename}</strong> yüklendi "
            f"({extracted.original_char_count:,} karakterin ilk {extracted.char_count:,} karakteri alındı; "
            f"maksimum {MAX_CHARS:,} karakter).</p>"
        )
    else:
        status_message = (
            f"<p style='color: green;'>📄 <strong>{safe_filename}</strong> yüklendi "
            f"({extracted.char_count:,} karakter çıkarıldı).</p>"
        )

    return extracted.text, update_char_count(extracted.text), status_message


def clear_document_for_gradio() -> tuple[str, str, str]:
    """Resets the text box, character count, and file status when a document is cleared."""
    return "", update_char_count(""), ""


def synthesize_for_gradio(
    text: str,
    normalize: bool,
    file_path: str | None = None,
    progress=None,
) -> tuple[tuple[int, np.ndarray], str, str]:
    """
    Synthesizes text (or an uploaded PDF/DOCX document) into audio using the loaded VITS model.
    Returns a tuple of (sample_rate, audio_numpy_array) for Gradio's Audio component.
    Returns None for the file path if synthesis fails.
    """
    if progress is None:
        progress = gr.Progress()
    progress(0, desc="Initializing synthesis...")

    if not text or not text.strip():
        if file_path:
            try:
                extracted = extract_text_from_file(
                    file_path, max_chars=MAX_CHARS, max_file_size_mb=MAX_FILE_SIZE_MB
                )
                text = extracted.text
            except DocumentProcessingError as exc:
                raise gr.Error(str(exc)) from exc
        else:
            raise gr.Error("Lütfen metin girin veya bir PDF/DOCX dosyası yükleyin.")

    model_id = MODEL_ID

    # --- Caching Logic Start ---
    # Create a unique key for the cache based on relevant inputs
    cache_key_str = f"{text}|{model_id}|{normalize}"
    cache_filename = hashlib.md5(cache_key_str.encode('utf-8')).hexdigest() + ".mp3"
    cache_path = os.path.join(CACHE_AUDIO_DIR, cache_filename)

    if os.path.exists(cache_path):
        if progress:
            progress(1.0, desc="Önbellekten yükleniyor...")
        
        # Load the cached MP3 using pydub
        cached_audio_segment = AudioSegment.from_mp3(cache_path)
        sample_rate = cached_audio_segment.frame_rate
        processed_audio = np.array(cached_audio_segment.get_array_of_samples()).astype(np.float32) / 32767.0
        
        return (
            (sample_rate, processed_audio),
            gr.update(value=cache_path, interactive=True),
            "<p style='color: green;'>✅ Önbellekten yüklendi.</p>",
        )
    # --- Caching Logic End ---

    try:
        model, tokenizer = load_model(model_id, progress=progress) # Pass progress to model_service
    except Exception as e:
        raise gr.Error(f"Model yüklenemedi: {str(e)}") from e

    sample_rate = model.config.sampling_rate

    if len(text) > MAX_CHARS:
        raise gr.Error(
            f"Text too long! Please keep it under {MAX_CHARS} characters.")

    cleaned_text = clean_text(text, normalize=normalize)
    if not cleaned_text:
        raise gr.Error(
            "Text is empty after cleaning. Please provide valid Turkish text.")

    # Use a reasonable max_chars for chunking
    chunks = chunk_text(cleaned_text, max_chars=500)
    logger.info("chars=%d  chunks=%d", len(cleaned_text), len(chunks))

    audio_numpy = synthesize_chunks(
        progress.tqdm(chunks, desc="Sentezleniyor...") if progress else chunks,
        model,
        tokenizer,
        42, # Fixed seed for reproducibility
    )

    audio_segment = create_audio_segment_from_numpy(audio_numpy, sample_rate)
    
    # Export to a temporary file first
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3", prefix="sentez_") as temp_output_file:
        audio_segment.export(temp_output_file.name, format="mp3")
        temp_file_path = temp_output_file.name

    # --- Caching Logic: Save to cache ---
    shutil.copy(temp_file_path, cache_path)
    os.remove(temp_file_path)
    logger.info(f"Audio cached to {cache_path}. Checking cache size...")
    clear_oldest_cache_files(CACHE_AUDIO_DIR, MAX_CACHE_SIZE_MB) # Clear cache after adding new file
    # --- Caching Logic End ---

    return (
        (sample_rate, audio_numpy),
        gr.update(value=cache_path, interactive=True),
        "<p style='color: blue;'>✨ Yeni sentezlendi ve önbelleğe alındı.</p>",
    )


def update_char_count(text: str) -> str:
    """Updates the character count display."""
    current_chars = len(text)
    remaining_chars = MAX_CHARS - current_chars
    color = "green" if remaining_chars >= 0 else "red"
    return (
        f"<p style='color: {color}; font-weight: bold;'>"
        f"Karakter Sayısı: {current_chars} / {MAX_CHARS} (Kalan: {remaining_chars})</p>"
    )


def render_interface(initial_loaded_model_id: str | None = None):
    """Renders the Gradio interface."""
    # Define the Gradio Interface
    with gr.Blocks(title="Yazıdan Sese TTS — Türkçe Metin Okuma") as demo:
        gr.Markdown("# 🔊 Yazıdan Sese TTS — Türkçe Metin Okuma")
        gr.Markdown(
            "Bu uygulama şu anda güvenilir çalışması kanıtlanmış `facebook/mms-tts-tur` modelini kullanır. "
            "Türkçe metin yazabilir veya **PDF / DOCX** dosyası yükleyerek doğrudan seslendirebilirsiniz."
        )

        with gr.Tab("Metin / Dosya Sentezi"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=1):
                    normalize_checkbox = gr.Checkbox(
                        label="Metin Normalizasyonu",
                        value=True,
                        info="Sayıları yazıya çevirir ve kısaltmaları açar.",
                    )

                    file_input = gr.File(
                        label=f"PDF veya DOCX Dosyası Yükle (Maks. {MAX_FILE_SIZE_MB} MB)",
                        file_types=list(SUPPORTED_DOCUMENT_EXTENSIONS),
                        file_count="single",
                        type="filepath",
                    )
                    file_status = gr.Markdown("")

                    text_input = gr.Textbox(
                        label="Metin (Türkçe)",
                        lines=10,
                        placeholder=(
                            "Merhaba dünya! Bu bir test cümlesidir. "
                            "Buraya Türkçe metin girebilir veya yukarıdan PDF / DOCX dosyası yükleyebilirsiniz."
                        ),
                        info=f"Maksimum {MAX_CHARS} karakter.",
                    )
                    char_count_display = gr.Markdown(update_char_count(""))

                    with gr.Row():
                        synthesize_button = gr.Button("Sentezle", variant="primary")
                        clear_button = gr.ClearButton(value="Temizle")
                        download_button = gr.DownloadButton("MP3 İndir", interactive=False)

                    cache_status_indicator = gr.Markdown("")

                with gr.Column(scale=1):
                    audio_output = gr.Audio(label="Sesi Dinle", type="numpy")

            file_input.upload(
                load_document_for_gradio,
                inputs=[file_input],
                outputs=[text_input, char_count_display, file_status],
            )
            file_input.clear(
                clear_document_for_gradio,
                outputs=[text_input, char_count_display, file_status],
            )
            text_input.change(
                update_char_count,
                inputs=[text_input],
                outputs=[char_count_display],
            )
            synthesize_button.click(
                synthesize_for_gradio,
                inputs=[text_input, normalize_checkbox, file_input],
                outputs=[audio_output, download_button, cache_status_indicator],
            )
            clear_button.add([
                file_input,
                file_status,
                text_input,
                char_count_display,
                audio_output,
                download_button,
                normalize_checkbox,
                cache_status_indicator,
            ])

        with gr.Tab("Sistem Durumu"):
            gr.Markdown("Uygulamanın ve sistem kaynaklarının durumunu kontrol edin.")
            health_check_button = gr.Button("Durum Kontrolü Yap")
            health_check_output = gr.Markdown()
            health_check_button.click(run_health_check, outputs=health_check_output)
        return demo
