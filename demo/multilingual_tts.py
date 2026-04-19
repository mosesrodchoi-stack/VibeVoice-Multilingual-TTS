"""
Multilingual TTS Pipeline
- English / Korean : VibeVoice-Realtime-0.5B
- Thai             : KhanomTan TTS (wannaphong/khanomtan-tts-v1.0)

Usage:
    python demo/multilingual_tts.py --text "Hello world" --lang en
    python demo/multilingual_tts.py --text "안녕하세요" --lang ko
    python demo/multilingual_tts.py --text "สวัสดีครับ" --lang th
    python demo/multilingual_tts.py --text "Hello 안녕 สวัสดี" --lang auto
"""

import argparse
import os
import sys
import re
import time
import torch


# ─────────────────────────────────────────────
# Language detection
# ─────────────────────────────────────────────

def detect_language(text: str) -> str:
    """Detect language from text characters. Returns 'en', 'ko', or 'th'."""
    thai_chars = len(re.findall(r'[\u0e00-\u0e7f]', text))
    korean_chars = len(re.findall(r'[\uac00-\ud7a3\u1100-\u11ff\u3130-\u318f]', text))
    if thai_chars > korean_chars and thai_chars > 0:
        return 'th'
    if korean_chars > 0:
        return 'ko'
    return 'en'


# ─────────────────────────────────────────────
# Thai TTS — KhanomTan (HuggingFace)
# ─────────────────────────────────────────────

def tts_thai(text: str, output_path: str) -> bool:
    """Generate Thai speech using KhanomTan TTS."""
    try:
        from transformers import pipeline as hf_pipeline
        print("[Thai TTS] Loading KhanomTan model (wannaphong/khanomtan-tts-v1.0)...")
        tts = hf_pipeline(
            "text-to-speech",
            model="wannaphong/khanomtan-tts-v1.0",
            device=0 if torch.cuda.is_available() else -1,
        )
        print(f"[Thai TTS] Synthesizing: {text[:60]}...")
        result = tts(text)
        audio = result["audio"]
        sr = result["sampling_rate"]

        import numpy as np
        import scipy.io.wavfile as wav
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        if audio.dtype != np.int16:
            audio = (audio * 32767).astype(np.int16)
        wav.write(output_path, sr, audio)
        print(f"[Thai TTS] Saved → {output_path}")
        return True
    except Exception as e:
        print(f"[Thai TTS] Error: {e}")
        print("  Install dependencies: pip install transformers scipy numpy")
        return False


# ─────────────────────────────────────────────
# English / Korean TTS — VibeVoice Realtime
# ─────────────────────────────────────────────

def _load_vibevoice(model_path: str, device: str):
    """Load VibeVoice model and processor."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from vibevoice.modular.modeling_vibevoice_streaming_inference import (
        VibeVoiceStreamingForConditionalGenerationInference,
    )
    from vibevoice.processor.vibevoice_streaming_processor import VibeVoiceStreamingProcessor

    processor = VibeVoiceStreamingProcessor.from_pretrained(model_path)

    if device == "mps":
        dtype, attn = torch.float32, "sdpa"
    elif device == "cuda":
        dtype, attn = torch.bfloat16, "flash_attention_2"
    else:
        dtype, attn = torch.float32, "sdpa"

    try:
        if device == "mps":
            model = VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
                model_path, torch_dtype=dtype, attn_implementation=attn, device_map=None
            ).to("mps")
        elif device == "cuda":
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
            device_map=(device if device in ("cuda", "cpu") else None),
            attn_implementation="sdpa",
        )
        if device == "mps":
            model.to("mps")

    model.eval()
    model.set_ddpm_inference_steps(num_steps=5)
    return processor, model


def tts_vibevoice(text: str, output_path: str, model_path: str, speaker: str, device: str) -> bool:
    """Generate English or Korean speech using VibeVoice Realtime."""
    import glob, copy

    try:
        processor, model = _load_vibevoice(model_path, device)

        # Find voice file
        voices_dir = os.path.join(os.path.dirname(__file__), "voices/streaming_model")
        pt_files = glob.glob(os.path.join(voices_dir, "**", "*.pt"), recursive=True)
        voice_map = {os.path.splitext(os.path.basename(f))[0].lower(): f for f in pt_files}

        voice_path = voice_map.get(speaker.lower())
        if not voice_path:
            voice_path = list(voice_map.values())[0] if voice_map else None
        if not voice_path:
            print(f"[VibeVoice] No voice files found in {voices_dir}")
            print("  Run: bash demo/download_experimental_voices.sh")
            return False

        print(f"[VibeVoice] Speaker: {speaker} ({voice_path})")
        print(f"[VibeVoice] Synthesizing: {text[:60]}...")

        all_prefilled = torch.load(voice_path, map_location=device, weights_only=False)
        clean_text = text.replace("\u2018", "'").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')

        inputs = processor.process_input_with_cached_prompt(
            text=clean_text,
            cached_prompt=all_prefilled,
            padding=True,
            return_tensors="pt",
            return_attention_mask=True,
        )
        inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}

        start = time.time()
        outputs = model.generate(
            **inputs,
            max_new_tokens=None,
            cfg_scale=1.5,
            tokenizer=processor.tokenizer,
            generation_config={"do_sample": False},
            verbose=False,
            all_prefilled_outputs=copy.deepcopy(all_prefilled),
        )
        print(f"[VibeVoice] Done in {time.time() - start:.1f}s")

        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        processor.save_audio(outputs.speech_outputs[0], output_path=output_path)
        print(f"[VibeVoice] Saved → {output_path}")
        return True

    except Exception as e:
        print(f"[VibeVoice] Error: {e}")
        return False


# ─────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────

def run(
    text: str,
    lang: str = "auto",
    output_path: str = "./outputs/output.wav",
    model_path: str = "microsoft/VibeVoice-Realtime-0.5B",
    speaker: str = "Carter",
    device: str = None,
):
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    print(f"Device: {device}")

    if lang == "auto":
        lang = detect_language(text)
        print(f"Detected language: {lang}")

    if lang == "th":
        return tts_thai(text, output_path)
    else:
        return tts_vibevoice(text, output_path, model_path, speaker, device)


def main():
    parser = argparse.ArgumentParser(description="Multilingual TTS: English / Korean / Thai")
    parser.add_argument("--text", type=str, required=True, help="Input text")
    parser.add_argument("--lang", type=str, default="auto",
                        choices=["auto", "en", "ko", "th"],
                        help="Language: auto | en | ko | th")
    parser.add_argument("--output", type=str, default="./outputs/output.wav",
                        help="Output WAV file path")
    parser.add_argument("--model_path", type=str,
                        default="microsoft/VibeVoice-Realtime-0.5B",
                        help="VibeVoice model path (for en/ko)")
    parser.add_argument("--speaker", type=str, default="Carter",
                        help="Speaker name for VibeVoice (en/ko only)")
    parser.add_argument("--device", type=str, default=None,
                        help="Device: cuda | mps | cpu (auto-detect if omitted)")
    args = parser.parse_args()

    success = run(
        text=args.text,
        lang=args.lang,
        output_path=args.output,
        model_path=args.model_path,
        speaker=args.speaker,
        device=args.device,
    )
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
