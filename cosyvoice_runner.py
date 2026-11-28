import sys
import os
import json
import torch
import torchaudio

sys.path.insert(0, '/home/pj-mcnerney/ai/CosyVoice')
sys.path.insert(0, '/home/pj-mcnerney/ai/CosyVoice/third_party/Matcha-TTS')

from cosyvoice.cli.cosyvoice import CosyVoice3

def main():
    if len(sys.argv) < 3:
        print("Usage: python cosyvoice_runner.py <request_json_path> <output_wav_path>", file=sys.stderr)
        sys.exit(1)

    req_path = sys.argv[1]
    out_wav = sys.argv[2]

    with open(req_path, "r", encoding="utf-8") as f:
        req = json.load(f)

    tts_text = (req.get("input") or "").strip()
    prompt_speech = req.get("prompt_audio_path")
    prompt_text = (req.get("prompt_text") or "").strip()
    instruct_text = (req.get("instruct_text") or req.get("instruct") or "").strip()
    speed = float(req.get("speed") or 1.0)

    voice_ref_name = req.get("voice")
    refs_dir = "/mnt/nvme_scratch/animation_pipeline/voice_refs"

    # Resolve reference prompt via prompt_audio_path or /mnt/nvme_scratch/animation_pipeline/voice_refs/{voice}.wav + {voice}.txt
    if not prompt_speech and voice_ref_name:
        cand_wav = os.path.join(refs_dir, f"{voice_ref_name}.wav")
        if os.path.exists(cand_wav):
            prompt_speech = cand_wav
            cand_txt = os.path.join(refs_dir, f"{voice_ref_name}.txt")
            if not prompt_text and os.path.exists(cand_txt):
                with open(cand_txt, "r", encoding="utf-8") as tf:
                    prompt_text = tf.read().strip()

    model_dir = '/home/pj-mcnerney/.cache/huggingface/hub/models--FunAudioLLM--Fun-CosyVoice3-0.5B-2512/snapshots/29e01c4e8d000f4bcd70751be16fa94bf3d85a18'
    cosyvoice = CosyVoice3(model_dir, fp16=True)

    if prompt_text and "<|endofprompt|>" not in prompt_text:
        formatted_prompt = f"You are a helpful assistant.<|endofprompt|>{prompt_text}"
    else:
        formatted_prompt = prompt_text

    if instruct_text and prompt_speech:
        instruct = instruct_text
        if not instruct.endswith("<|endofprompt|>"):
            instruct = f"{instruct}<|endofprompt|>"
        if not instruct.startswith("You are a helpful assistant."):
            instruct = f"You are a helpful assistant. {instruct}"
        chunks = list(cosyvoice.inference_instruct2(tts_text, instruct, prompt_speech, stream=False, speed=speed))
    elif prompt_speech and formatted_prompt:
        chunks = list(cosyvoice.inference_zero_shot(tts_text, formatted_prompt, prompt_speech, stream=False, speed=speed))
    elif prompt_speech:
        v3_tts = tts_text if "<|endofprompt|>" in tts_text else f"You are a helpful assistant.<|endofprompt|>{tts_text}"
        chunks = list(cosyvoice.inference_cross_lingual(v3_tts, prompt_speech, stream=False, speed=speed))
    else:
        default_ref = "/home/pj-mcnerney/ai/CosyVoice/asset/zero_shot_prompt.wav"
        v3_tts = tts_text if "<|endofprompt|>" in tts_text else f"You are a helpful assistant.<|endofprompt|>{tts_text}"
        chunks = list(cosyvoice.inference_cross_lingual(v3_tts, default_ref, stream=False, speed=speed))

    if not chunks:
        print("CosyVoice produced no audio chunks", file=sys.stderr)
        sys.exit(1)

    audio = torch.concat([c['tts_speech'] for c in chunks], dim=1)
    torchaudio.save(out_wav, audio, cosyvoice.sample_rate)
    print(f"Generated {out_wav} successfully")

if __name__ == "__main__":
    main()
