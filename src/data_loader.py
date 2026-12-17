"""Index RAVDESS speech files. Name format: modality-channel-emotion-intensity-statement-repetition-actor."""
import pandas as pd
import config

def load_metadata(data_dir=config.DATA_DIR):
    rows = {}
    song_files = 0
    for path in sorted(data_dir.rglob("*.wav")):
        p = path.stem.split("-")
        if len(p) != 7:
            continue
        if p[1] == "02":
            song_files += 1
            continue
        if p[1] != "01":  # speech only
            continue
        rows[path.name] = dict(path=str(path), emotion=config.EMOTIONS[int(p[2]) - 1],
                               intensity=int(p[3]), statement=int(p[4]),
                               repetition=int(p[5]), actor=int(p[6]))
    if not rows:
        if song_files:
            raise FileNotFoundError(
                f"No RAVDESS speech WAV files found in {data_dir}. "
                f"Found {song_files} song clips instead. Extract "
                "Audio_Speech_Actors_01-24.zip here; speech filenames contain "
                "'03-01-' (song filenames contain '03-02-')."
            )
        raise FileNotFoundError(f"No RAVDESS speech WAV files found in {data_dir}")
    return pd.DataFrame(rows.values())  # keyed by name, so duplicate folders are ignored
