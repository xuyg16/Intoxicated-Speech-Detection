import audiofile
import opensmile
from pathlib import Path
import re
import json

class ExtractFeatures:
    def __init__(self):
        self.features_dict = {"intoxicated": {}, "sober": {}}

    def extract_features_opensmile_Functionals(self, audio):
        signal, sampling_rate = audiofile.read(audio, always_2d=True,) # the audio data should always be represented as a 2-dimensional array.
        smile = opensmile.Smile(
            feature_set=opensmile.FeatureSet.eGeMAPSv02,
            feature_level='func',)
        features_functionals = smile.process_signal(signal, sampling_rate)

        return features_functionals.to_dict('list')


    def extract_features_opensmile_LLDs(self, audio):
        signal, sampling_rate = audiofile.read(audio, always_2d=True,)
        smile = opensmile.Smile(
            feature_set=opensmile.FeatureSet.eGeMAPSv02,
            feature_level=opensmile.FeatureLevel.LowLevelDescriptiors,)
        features_LLDs = smile.process_signal(signal, sampling_rate)
        return features_LLDs.to_dict('list')

    def extract_files(self, source_dir, regex_pattern_a, regex_pattern_na, out_file):
        source_dir = Path(source_dir)
        for sub_dir in source_dir.glob("**/"):
            # Check if the directory matches the regex pattern
            if sub_dir.is_dir() and re.match(regex_pattern_a, sub_dir.name):
                for wav_file in sub_dir.glob("*.wav"):
                    self.features_dict["intoxicated"] = self.extract_features_opensmile_LLDs(wav_file)
            elif sub_dir.is_dir() and re.match(regex_pattern_na, sub_dir.name):
                for wav_file in sub_dir.glob(".wav"):   
                    self.features_dict["sober"] = self.extract_features_opensmile_LLDs(wav_file)
        with open(out_file, 'w') as out:
            json.dump(self.features_dict, out, sort_keys=True, ident=4)


regex_pattern_a = r'^ses(10|30)\d*$'
regex_pattern_na = r'^ses(20|40|50|60)\d*$'
source_dir = "/mount/studenten/arbeitsdaten-studenten1/team-lab-phonetics/2024/data/ALC" 
opensmile_feature_extraction = ExtractFeatures()
opensmile_feature_extraction.extract_files(source_dir, regex_pattern_a, regex_pattern_na)
