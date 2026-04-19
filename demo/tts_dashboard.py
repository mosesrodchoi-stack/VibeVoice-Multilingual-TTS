"""
Multilingual TTS Dashboard (Gradio)
- English          : VibeVoice-Realtime-0.5B
- Korean / Thai    : edge-tts (Microsoft Edge TTS)

Run:
    python demo/tts_dashboard.py
    python demo/tts_dashboard.py --model_path microsoft/VibeVoice-Realtime-0.5B --share
"""

import argparse
import copy
import glob
import os
import re
import sys
import tempfile
import time

import gradio as gr
import numpy as np
import scipy.io.wavfile as wav
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# ─────────────────────────────────────────────
# Device
# ─────────────────────────────────────────────

def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"

DEVICE = get_device()

# ─────────────────────────────────────────────
# Voice file scan
# ─────────────────────────────────────────────

VOICES_DIR = os.path.join(os.path.dirname(__file__), "voices/streaming_model")

def scan_voices():
    """Return dict: display_label -> .pt path"""
    if not os.path.exists(VOICES_DIR):
        return {}
    result = {}
    for pt in sorted(glob.glob(os.path.join(VOICES_DIR, "**", "*.pt"), recursive=True)):
        name = os.path.splitext(os.path.basename(pt))[0]  # e.g. kr-Spk0_woman
        prefix = name.split("-")[0].upper()                # KR
        label = f"[{prefix}] {name}"
        result[label] = pt
    return result

VOICE_MAP = scan_voices()
VOICE_LABELS = list(VOICE_MAP.keys())

def voices_for_lang(lang: str):
    prefix_map = {"en": "[EN]", "ko": "[KR]", "th": None}
    prefix = prefix_map.get(lang)
    if prefix is None:
        return []
    filtered = [v for v in VOICE_LABELS if v.startswith(prefix)]
    return filtered if filtered else VOICE_LABELS[:1]


# ─────────────────────────────────────────────
# Language detection
# ─────────────────────────────────────────────

def detect_language(text: str) -> str:
    thai = len(re.findall(r"[\u0e00-\u0e7f]", text))
    korean = len(re.findall(r"[\uac00-\ud7a3\u1100-\u11ff\u3130-\u318f]", text))
    if thai > korean and thai > 0:
        return "th"
    if korean > 0:
        return "ko"
    return "en"


# ─────────────────────────────────────────────
# Model cache (lazy load)
# ─────────────────────────────────────────────

_vibevoice_cache = {}   # model_path -> (processor, model)


def load_vibevoice(model_path: str):
    global _vibevoice_cache
    if model_path in _vibevoice_cache:
        return _vibevoice_cache[model_path]

    from vibevoice.modular.modeling_vibevoice_streaming_inference import (
        VibeVoiceStreamingForConditionalGenerationInference,
    )
    from vibevoice.processor.vibevoice_streaming_processor import VibeVoiceStreamingProcessor

    dtype = torch.float32 if DEVICE in ("mps", "cpu") else torch.bfloat16
    attn = "sdpa" if DEVICE in ("mps", "cpu") else "flash_attention_2"

    processor = VibeVoiceStreamingProcessor.from_pretrained(model_path)
    try:
        if DEVICE == "mps":
            model = VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
                model_path, torch_dtype=dtype, attn_implementation=attn, device_map=None
            ).to("mps")
        elif DEVICE == "cuda":
            model = VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
                model_path, torch_dtype=dtype, device_map="cuda", attn_implementation=attn
            )
        else:
            model = VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
                model_path, torch_dtype=dtype, device_map="cpu", attn_implementation=attn
            )
    except Exception:
        model = VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
            model_path, torch_dtype=dtype,
            device_map=(DEVICE if DEVICE in ("cuda", "cpu") else None),
            attn_implementation="sdpa",
        )
        if DEVICE == "mps":
            model.to("mps")

    model.eval()
    model.set_ddpm_inference_steps(num_steps=5)
    _vibevoice_cache[model_path] = (processor, model)
    return processor, model


# ─────────────────────────────────────────────
# TTS functions
# ─────────────────────────────────────────────

EDGE_TTS_VOICES = {
    "ko": "ko-KR-InJoonNeural",
    "th": "th-TH-NiwatNeural",
}

def synthesize_edge_tts(text: str, lang: str):
    """Generate speech using edge-tts for Korean and Thai."""
    import asyncio
    import edge_tts
    from pydub import AudioSegment

    voice = EDGE_TTS_VOICES.get(lang, "ko-KR-InJoonNeural")

    async def _run():
        communicate = edge_tts.Communicate(text, voice=voice)
        tmp_mp3 = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False)
        await communicate.save(tmp_mp3.name)
        return tmp_mp3.name

    mp3_path = asyncio.run(_run())
    audio = AudioSegment.from_mp3(mp3_path)
    tmp_wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    audio.export(tmp_wav.name, format="wav")
    os.unlink(mp3_path)
    return tmp_wav.name, audio.frame_rate, len(audio) / 1000.0


def _prepare_prefilled(data, device):
    """Load voice cache, convert BFloat16→Float32 (required for MPS), move to device."""
    def fix_tensor(t):
        if not isinstance(t, torch.Tensor):
            return t
        if t.dtype == torch.bfloat16:
            t = t.to(torch.float32)
        return t.to(device)

    def fix_section(section):
        for attr in list(vars(section)):
            val = getattr(section, attr)
            if isinstance(val, torch.Tensor):
                setattr(section, attr, fix_tensor(val))
            elif hasattr(val, "key_cache") and hasattr(val, "value_cache"):
                # DynamicCache
                val.key_cache   = [fix_tensor(t) for t in val.key_cache]
                val.value_cache = [fix_tensor(t) for t in val.value_cache]
        return section

    if isinstance(data, dict):
        return {k: fix_section(v) if hasattr(v, "__dict__") else fix_tensor(v)
                for k, v in data.items()}
    return data


def synthesize_vibevoice(text: str, voice_path: str, model_path: str):
    processor, model = load_vibevoice(model_path)

    all_prefilled = _prepare_prefilled(torch.load(voice_path, map_location="cpu", weights_only=False), DEVICE)

    clean = text.replace("\u2018", "'").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')

    inputs = processor.process_input_with_cached_prompt(
        text=clean,
        cached_prompt=all_prefilled,
        padding=True,
        return_tensors="pt",
        return_attention_mask=True,
    )
    inputs = {k: v.to(DEVICE) if torch.is_tensor(v) else v for k, v in inputs.items()}
    # deepcopy AFTER process_input_with_cached_prompt modifies all_prefilled in-place
    all_prefilled_for_gen = copy.deepcopy(all_prefilled)

    start = time.time()
    outputs = model.generate(
        **inputs,
        max_new_tokens=None,
        cfg_scale=1.5,
        tokenizer=processor.tokenizer,
        generation_config={"do_sample": False},
        verbose=False,
        all_prefilled_outputs=all_prefilled_for_gen,
    )
    elapsed = time.time() - start

    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    processor.save_audio(outputs.speech_outputs[0], output_path=tmp.name)
    import soundfile as sf
    info = sf.info(tmp.name)
    return tmp.name, info.samplerate, info.duration, elapsed


# ─────────────────────────────────────────────
# Main generate callback
# ─────────────────────────────────────────────

def generate(text, lang_choice, voice_label, model_path):
    if not text.strip():
        return None, "⚠️ 텍스트를 입력해주세요."

    # Resolve language
    lang = lang_choice if lang_choice != "🔍 자동 감지" else detect_language(text)
    lang_display = {"en": "영어", "ko": "한국어", "th": "태국어"}.get(lang, lang)

    try:
        if lang in ("ko", "th"):
            t0 = time.time()
            audio_path, sr, duration = synthesize_edge_tts(text, lang)
            elapsed = time.time() - t0
            voice_name = EDGE_TTS_VOICES.get(lang, "")
            flag = "🇰🇷" if lang == "ko" else "🇹🇭"
            info = (
                f"**언어:** {lang_display} {flag}  |  **엔진:** Microsoft Edge TTS\n"
                f"**보이스:** {voice_name}  |  **음성 길이:** {duration:.1f}초  |  **생성 시간:** {elapsed:.1f}초"
            )
        else:
            if not voice_label or voice_label not in VOICE_MAP:
                candidates = voices_for_lang(lang)
                voice_label = candidates[0] if candidates else (VOICE_LABELS[0] if VOICE_LABELS else None)
            if not voice_label:
                return None, "⚠️ 보이스 파일을 찾을 수 없습니다."

            voice_path = VOICE_MAP[voice_label]
            audio_path, sr, duration, elapsed = synthesize_vibevoice(text, voice_path, model_path)
            info = (
                f"**언어:** {lang_display} 🇺🇸  |  **엔진:** VibeVoice Realtime\n"
                f"**스피커:** {voice_label}  |  **음성 길이:** {duration:.1f}초  |  **생성 시간:** {elapsed:.1f}초"
            )

        return audio_path, info

    except Exception as e:
        return None, f"❌ 오류 발생: {e}"


def on_lang_change(lang_choice):
    """Update voice dropdown when language changes."""
    if lang_choice == "🇹🇭 태국어":
        return gr.update(choices=[], value=None, visible=False)
    lang_code = {"🇺🇸 영어": "en", "🇰🇷 한국어": "ko"}.get(lang_choice, "en")
    candidates = voices_for_lang(lang_code)
    return gr.update(choices=candidates, value=candidates[0] if candidates else None, visible=True)


# ─────────────────────────────────────────────
# Gradio UI
# ─────────────────────────────────────────────

LANG_OPTIONS = ["🔍 자동 감지", "🇺🇸 영어", "🇰🇷 한국어", "🇹🇭 태국어"]
LANG_CODE_MAP = {
    "🔍 자동 감지": "auto",
    "🇺🇸 영어": "en",
    "🇰🇷 한국어": "ko",
    "🇹🇭 태국어": "th",
}

def build_ui(model_path: str):
    with gr.Blocks(title="Multilingual TTS") as demo:
        gr.Markdown(
            """
            # 🎙️ Multilingual TTS Dashboard
            **영어 · 한국어 · 태국어** 텍스트를 음성으로 변환합니다.

            | 언어 | 엔진 |
            |------|------|
            | 🇺🇸 영어 | VibeVoice-Realtime-0.5B |
            | 🇰🇷 한국어 | Microsoft Edge TTS (ko-KR-InJoonNeural) |
            | 🇹🇭 태국어 | Microsoft Edge TTS (th-TH-NiwatNeural) |
            """
        )

        with gr.Row():
            with gr.Column(scale=3):
                text_input = gr.Textbox(
                    label="텍스트 입력",
                    placeholder="여기에 텍스트를 입력하세요...\nHello! / 안녕하세요! / สวัสดีครับ",
                    lines=5,
                )
                with gr.Row():
                    lang_radio = gr.Radio(
                        choices=LANG_OPTIONS,
                        value="🔍 자동 감지",
                        label="언어 선택",
                    )
                _default_voice = next((v for v in VOICE_LABELS if "[EN]" in v), VOICE_LABELS[0] if VOICE_LABELS else None)
                voice_dropdown = gr.Dropdown(
                    choices=VOICE_LABELS,
                    value=_default_voice,
                    label="스피커 (영어/한국어)",
                    visible=True,
                )
                generate_btn = gr.Button("🔊 음성 생성", variant="primary", size="lg")

            with gr.Column(scale=2):
                audio_out = gr.Audio(label="생성된 음성", type="filepath")
                info_out = gr.Markdown(label="정보")

        # Examples
        gr.Markdown("### 예시 텍스트")
        gr.Examples(
            examples=[
                ["Hello! Welcome to the VibeVoice multilingual TTS demo.", "🇺🇸 영어", VOICE_LABELS[0] if VOICE_LABELS else ""],
                ["안녕하세요! 다국어 음성 합성 데모입니다.", "🇰🇷 한국어", next((v for v in VOICE_LABELS if "[KR]" in v), VOICE_LABELS[0] if VOICE_LABELS else "")],
                ["สวัสดีครับ ยินดีต้อนรับสู่การสาธิตการสังเคราะห์เสียง", "🇹🇭 태국어", VOICE_LABELS[0] if VOICE_LABELS else ""],
                ["VibeVoice supports long-form speech generation with multiple speakers and languages.", "🔍 자동 감지", VOICE_LABELS[0] if VOICE_LABELS else ""],
            ],
            inputs=[text_input, lang_radio, voice_dropdown],
        )

        # Events
        lang_radio.change(
            fn=on_lang_change,
            inputs=[lang_radio],
            outputs=[voice_dropdown],
        )

        generate_btn.click(
            fn=lambda text, lang, voice: generate(
                text,
                LANG_CODE_MAP.get(lang, "auto"),
                voice,
                model_path,
            ),
            inputs=[text_input, lang_radio, voice_dropdown],
            outputs=[audio_out, info_out],
        )

        gr.Markdown(
            f"---\n**Device:** `{DEVICE}` | "
            f"**VibeVoice model:** `{model_path}` | "
            f"**Available voices:** {len(VOICE_LABELS)}"
        )

    return demo


def main():
    parser = argparse.ArgumentParser(description="Multilingual TTS Dashboard")
    parser.add_argument("--model_path", type=str,
                        default="microsoft/VibeVoice-Realtime-0.5B")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true",
                        help="Create public Gradio share link")
    args = parser.parse_args()

    print(f"Device: {DEVICE}")
    print(f"Available voices: {len(VOICE_LABELS)}")
    if not VOICE_LABELS:
        print("⚠️  No voice files found. Run: bash demo/download_experimental_voices.sh")

    demo = build_ui(args.model_path)
    demo.launch(server_port=args.port, share=args.share, theme=gr.themes.Soft())


if __name__ == "__main__":
    main()
