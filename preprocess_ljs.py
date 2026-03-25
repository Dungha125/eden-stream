"""
@author: edenmyn
@email: edenmyn
@time: 2022/10/1 10:00
@DESC: 

"""
from utils.display import *
from utils.dsp import *
from utils import hparams as hp
from multiprocessing import Pool, cpu_count
from utils.paths import Paths
import pickle
from text.en_util import text_to_sequence
from utils.files import get_files
from pathlib import Path
import argparse
from energy_weight_processor import prepare_energy_weight


paths = Paths(hp.data_path, speaker="ljs")


def convert_file(path: Path):
    y = load_wav(path)
    peak = np.abs(y).max()
    y /= peak
    mel = melspectrogram(y, np=True)
    quant = float_2_label(y, bits=16)
    return mel.astype(np.float32), quant.astype(np.int64)


def process_wav(path: Path):
    wav_id = path.stem
    try:
        m, x = convert_file(path)
        np.save(paths.mel / f"{wav_id}.npy", m, allow_pickle=False)
        np.save(paths.quant / f"{wav_id}.npy", x, allow_pickle=False)
        return wav_id, m.shape[-1]
    except Exception as e:
        # Some wav files can be corrupted / truncated -> librosa/audioread may raise EOFError.
        # Skip those samples so preprocessing can continue.
        log.warning(f"Skipping wav '{path}' due to error: {type(e).__name__}: {e}")
        return None


def main(wav_path, n_workers=4, max_items: int | None = None):
    # 0. wav processing
    simple_table([
        ('Sample Rate', hp.sample_rate),
        ('Bit Depth', hp.bits),
        ('Hop Length', hp.hop_length),
        ('CPU Usage', f'{n_workers}/{cpu_count()}')
    ])
    print("wav processing........")
    wav_files = get_files(Path(wav_path) / "audio", ".wav")
    if max_items is not None:
        wav_files = wav_files[:max_items]
    pool = Pool(processes=n_workers)
    dataset = []
    for i, result in enumerate(pool.imap_unordered(process_wav, wav_files), 1):
        if result is not None:
            item_id, length = result
            dataset += [(item_id, length)]
        bar = progbar(i, len(wav_files))
        message = f"{bar} {i}/{len(wav_files)} "
        stream(message)
    with open(paths.data / 'dataset.pkl', 'wb') as f:
        pickle.dump(dataset, f)
    wanted_ids = {item_id for item_id, _len in dataset}

    # 1. phone processing
    log.info(f"data path is {paths.data}, token type:{hp.token_type}")
    print("wav processing........")
    meta_file = get_files(wav_path, ".csv")[0]
    with open(meta_file, "r", encoding="utf-8") as f:
        lines = f.readlines()
        for i, line in enumerate(lines):
            line = line.strip()
            items = line.split("|")
            # Some datasets store IDs like `0.wav` while wav stems are `0`.
            # Using `Path(...).stem` makes it compatible with both styles.
            id = Path(items[0]).stem
            text = items[-1]
            if id not in wanted_ids:
                continue
            if hp.token_type == "char":
                phone = np.array(text_to_sequence(text, token_type="char"))
            else:
                phone = np.array(text_to_sequence(text, token_type="ph"))
            np.save(paths.phone / f"{id}.npy", phone, allow_pickle=False)
            bar = progbar(i, len(lines))
            message = f'{bar} {i}/{len(lines)} '
            stream(message)
    pool.close()

    # 2. energy_weight prepare
    print("prepare energy weight........")
    pool = Pool(processes=n_workers)
    for i, item_id in enumerate(pool.imap_unordered(prepare_energy_weight, dataset), 1):
        bar = progbar(i, len(dataset))
        message = f'{bar} {i}/{len(dataset)} '
        stream(message)
    pool.close()
    print(f'\n\nCompleted. total number of training items is {len(dataset)} \n')


if __name__ == "__main__":
    # make sure the speaker is "ljs" if dataset "LJSpeech"
    assert hp.speaker == "ljs"
    # set the path to the LJSpeech dataset
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-p", "--wav_path", type=str, required=False, help="path to ljspeech dataset"
    )
    parser.add_argument("-n", "--n_workers", type=int, default=4)
    parser.add_argument("--max-items", type=int, default=None, help="debug: limit number of samples")
    args = parser.parse_args()
    if not args.wav_path:
        raise ValueError("Missing --wav_path. Example: --wav_path dataset_vi_20k")
    main(args.wav_path, n_workers=args.n_workers, max_items=args.max_items)

