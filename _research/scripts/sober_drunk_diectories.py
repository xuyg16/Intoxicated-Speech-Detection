# make two directories for sober and drunk
import audiofile
import opensmile
from pathlib import Path
import re
import shutil


def extract_features_opensmile_Functionals(audio):
    # the audio data should always be represented as a 2-dimensional array.
    signal, sampling_rate = audiofile.read(audio, always_2d=True,)
    smile = opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level='func',)
    features_functionals = smile.process_signal(signal, sampling_rate)

    return features_functionals.to_dict('list')


def extract_features_opensmile_LLDs(audio):
    signal, sampling_rate = audiofile.read(audio, always_2d=True,)
    smile = opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.LowLevelDescriptiors,)
    features_LLDs = smile.process_signal(signal, sampling_rate)
    return features_LLDs.to_dict('list')


def extract_files(
        source_dir, regex_pattern_a,
        regex_pattern_na, destination_dir):
    source_dir = Path(source_dir)
    # Create directories
    destination_dir = Path(destination_dir)
    # create parent directories if needed
    destination_dir.mkdir(parents=True, exist_ok=True)
    category_name_a = "intoxicated_audios"  # create drunk save path
    intoxicated_audios_save_path = destination_dir / category_name_a
    category_name_na = "sober_audios"  # create sober save path
    sober_audios_save_path = destination_dir / category_name_na
    for sub_dir in source_dir.glob("**/"):
        # Check if the directory matches the regex pattern
        if sub_dir.is_dir() and re.match(regex_pattern_a, sub_dir.name):
            for wav_file in sub_dir.glob("*.wav"):
                extract_drunk_audios_path = intoxicated_audios_save_path \
                    / wav_file.name
                shutil.copy(wav_file, extract_drunk_audios_path)
        elif sub_dir.is_dir() and re.match(regex_pattern_na, sub_dir.name):
            for wav_file in sub_dir.glob(".wav"):
                extract_sober_audios_path = sober_audios_save_path \
                      / wav_file.name
                shutil.copy(wav_file, extract_sober_audios_path)


source_dir = "/mount/studenten/arbeitsdaten-studenten1 \
     /team-lab-phonetics/2024/data/ALC"
regex_pattern_a = r'^ses(10|30)\d*$'
regex_pattern_na = r'^ses(20|40|50|60)\d*$'
destination_dir = "/mount/studenten/arbeitsdaten-studenten1/\
    team-lab-phonetics/2024/student_directories/Mandarin/\
        intoxicated-speech-detection"
extract_files(source_dir, regex_pattern_a, regex_pattern_na, destination_dir)
