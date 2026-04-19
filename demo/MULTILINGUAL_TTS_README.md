# Multilingual TTS Pipeline

영어 / 한국어 / 태국어 통합 TTS 파이프라인

| 언어 | 엔진 | 모델 |
|------|------|------|
| 영어 (en) | VibeVoice Realtime | microsoft/VibeVoice-Realtime-0.5B |
| 한국어 (ko) | VibeVoice Realtime | microsoft/VibeVoice-Realtime-0.5B |
| 태국어 (th) | KhanomTan TTS | wannaphong/khanomtan-tts-v1.0 |

---

## 설치

```bash
# VibeVoice (영어/한국어)
pip install -e .[streamingtts]

# 한국어 실험적 보이스 다운로드
bash demo/download_experimental_voices.sh

# 태국어 (KhanomTan)
pip install transformers scipy numpy
```

---

## 사용법

### 영어
```bash
python demo/multilingual_tts.py --text "Hello, this is a test." --lang en
```

### 한국어
```bash
python demo/multilingual_tts.py --text "안녕하세요, 테스트입니다." --lang ko
```

### 태국어
```bash
python demo/multilingual_tts.py --text "สวัสดีครับ นี่คือการทดสอบ" --lang th
```

### 자동 감지 (언어 자동 판별)
```bash
python demo/multilingual_tts.py --text "สวัสดี안녕Hello" --lang auto
```

### 출력 파일 지정
```bash
python demo/multilingual_tts.py --text "안녕하세요" --lang ko --output ./my_output.wav
```

### 스피커 변경 (영어/한국어)
```bash
python demo/multilingual_tts.py --text "Hello" --lang en --speaker Wayne
```

---

## 옵션

| 옵션 | 기본값 | 설명 |
|------|--------|------|
| `--text` | (필수) | 변환할 텍스트 |
| `--lang` | auto | 언어: auto / en / ko / th |
| `--output` | ./outputs/output.wav | 출력 WAV 경로 |
| `--model_path` | microsoft/VibeVoice-Realtime-0.5B | VibeVoice 모델 |
| `--speaker` | Carter | 스피커 이름 (en/ko) |
| `--device` | 자동감지 | cuda / mps / cpu |
