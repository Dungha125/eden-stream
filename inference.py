"""
@author: edenmyn
@email: edenmyn
@time: 2022/10/1 13:40
@DESC:
"""

from models.edenTTS import EdenTTS
from hparams import hparams as hp
from utils.paths import Paths
import torch

import time
from utils.dsp import save_wav
from pathlib import Path
import os
from utils.log_util import get_logger
import numpy as np
from text.en_util import text_to_sequence
import argparse

from hifigan import vocoder

device = "cpu"
log = get_logger(__name__)
vocoder.to(device)


def safe_load_tts(tts_model, tts_model_path: str):
    try:
        tts_model.load(tts_model_path)
        return True
    except Exception as e:
        log.warning(
            f"Warning: failed to load TTS checkpoint '{tts_model_path}': {type(e).__name__}: {e}. "
            "Proceeding with randomly initialized model."
        )
        return False


def m_inference(tts_model, out_path, texts):
    for text in texts:
        log.info(f"processing text: {text}")
        phones = text_to_sequence(text)
        phones = torch.tensor(phones).long().unsqueeze(0).to(device)
        s1 = time.time()
        mel_pred = tts_model.inference(phones)
        log.info(f"acoustic model inferance time {time.time() - s1}s")
        with torch.no_grad():
            audio = vocoder(mel_pred.transpose(1, 2))
        file = os.path.join(out_path, f'{text[:40]}.wav')
        wav = audio.squeeze().cpu().detach().numpy()
        peak = np.abs(wav).max()
        wav = wav / peak
        save_wav(wav, file)
        log.info(f"Synthesized wave saved at: {file}")


def _chunked_vocode_from_mel_stream(
    mel_stream,
    chunkwise_vocoder,
    hop_length: int,
    vocoder_overlap_mel_frames: int = 0,
):
    """
    Consume a generator of mel chunks (1, frames, n_mels) and vocode each chunk.
    Returns concatenated waveform.

    Note:
    - This assumes mel chunks are aligned such that total frames * hop_length
      equals the desired output length.
    - If `vocoder_overlap_mel_frames > 0`, we discard the first
      `vocoder_overlap_mel_frames * hop_length` samples for every chunk after
      the first one to avoid duplicate audio.
    """
    audio_chunks = []
    discard_samples = vocoder_overlap_mel_frames * hop_length
    for i, mel_chunk in enumerate(mel_stream):
        # HiFiGAN expects (B, n_mels, T)
        audio = chunkwise_vocoder(mel_chunk.transpose(1, 2))
        wav = audio.squeeze().cpu().detach().numpy()
        if i > 0 and discard_samples > 0:
            # Near the end of utterance, the actual overlap can be shorter than
            # `vocoder_overlap_mel_frames`; cap the discard length to avoid keeping duplicates.
            wav = wav[min(discard_samples, wav.size):]
        audio_chunks.append(wav)
    if not audio_chunks:
        return np.zeros((0,), dtype=np.float32)
    return np.concatenate(audio_chunks, axis=0)


def m_inference_streaming(
    tts_model,
    out_path,
    texts,
    mel_chunk_frames=20,
    vocoder_overlap_mel_frames: int = 10,
):
    """
    Streaming-style inference:
    - Eden yields mel chunks progressively via `tts_model.inference_stream`
    - Vocoder runs chunk-by-chunk so audio can be produced earlier
    """
    for text in texts:
        log.info(f"processing text: {text}")
        phones = text_to_sequence(text)
        phones = torch.tensor(phones).long().unsqueeze(0).to(device)

        s1 = time.time()
        mel_stream = tts_model.inference_stream(
            phones,
            delta=None,
            d_control=1.0,
            mel_chunk_frames=mel_chunk_frames,
            vocoder_overlap_mel_frames=vocoder_overlap_mel_frames,
            # Let decoder lookahead be auto-estimated
        )

        log.info("acoustic model streaming inference started")
        with torch.no_grad():
            wav = _chunked_vocode_from_mel_stream(
                mel_stream,
                vocoder,
                hp.hop_length,
                vocoder_overlap_mel_frames=vocoder_overlap_mel_frames,
            )
        log.info(f"acoustic+vocoder streaming total time {time.time() - s1}s")

        file = os.path.join(out_path, f"{text[:40]}.wav")
        if wav.size == 0:
            log.warning("Empty waveform, skip saving")
            continue

        peak = np.abs(wav).max()
        if peak > 0:
            wav = wav / peak
        save_wav(wav, file)
        log.info(f"Synthesized wave saved at: {file}")


def inference(texts):
    if type(texts) == str:
        texts = [texts]
    tts_model = EdenTTS(hp).to(device)
    tts_model_id = hp.tts_model_id
    paths = Paths(hp.data_path, tts_model_id)
    tts_model_path = paths.tts_latest_weights
    if not os.path.exists(tts_model_path):
        print(f"{tts_model_path} do not exist")
        return
    out_path = paths.tts_output
    os.makedirs(out_path, exist_ok=True)
    safe_load_tts(tts_model, tts_model_path)
    tts_model.to(device)
    m_inference(tts_model, out_path, texts)


if __name__ == "__main__":
    assert hp.speaker == "ljs"
    # set the path to the LJSpeech dataset
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-t", "--text", type=str, required=True, help="input text"
    )
    parser.add_argument(
        "--stream-vocoder",
        action="store_true",
        help="Enable streaming-style chunk vocoding (Eden yields mel chunks).",
    )
    parser.add_argument(
        "--mel-chunk-frames",
        type=int,
        default=20,
        help="Number of mel frames per chunk yielded by Eden.",
    )
    parser.add_argument(
        "--vocoder-overlap-mel-frames",
        type=int,
        default=10,
        help="Overlap mel frames between consecutive chunks for smoother stitching.",
    )
    args = parser.parse_args()
    if args.stream_vocoder:
        # Streaming-style path
        if type(args.text) == str:
            texts = [args.text]
        else:
            texts = args.text
        tts_model = EdenTTS(hp).to(device)
        tts_model_id = hp.tts_model_id
        paths = Paths(hp.data_path, tts_model_id)
        tts_model_path = paths.tts_latest_weights
        if not os.path.exists(tts_model_path):
            print(f"{tts_model_path} do not exist")
            raise SystemExit(1)
        out_path = paths.tts_output
        os.makedirs(out_path, exist_ok=True)
        safe_load_tts(tts_model, tts_model_path)
        tts_model.to(device)
        m_inference_streaming(
            tts_model,
            out_path,
            texts,
            mel_chunk_frames=args.mel_chunk_frames,
            vocoder_overlap_mel_frames=args.vocoder_overlap_mel_frames,
        )
    else:
        inference(args.text)



