import os
import json
import parselmouth
import audiofile
import opensmile
import numpy as np


def extract_features(filename):
    features = {}
    snd = parselmouth.Sound(filename)
    pitch = snd.to_pitch(time_step=0.01, pitch_floor=75, pitch_ceiling=600)
    pitch_array = pitch.selected_array['frequency']
    intensity = snd.to_intensity()
    formants = snd.to_formant_burg(max_number_of_formants=5)
    f1, f2, f3 = [], [], []
    for t in formants.ts():
        if intensity.get_value(t) > 0:
            f1.append(formants.get_value_at_time(1, t))
            f2.append(formants.get_value_at_time(2, t))
            f3.append(formants.get_value_at_time(3, t))
        else:
            f1.append(np.nan)
            f2.append(np.nan)
            f3.append(np.nan)
    mfcc = snd.to_mfcc(number_of_coefficients=12).to_array()
    for i in range(13):
        mfcc_i = "mfcc" + str(i)
        features[mfcc_i] = mfcc[i]

    features['pitch'] = pitch_array
    features['intensity'] = intensity.values[0]
    features['formants'] = [f1, f2, f3]

    return features


def extract_all(input_dir, out_file):
    features_dict = {}
    for sub_dirs in os.listdir(os.path.join(input_dir)):
        for wav in os.listdir(os.path.join(input_dir, sub_dirs)):
            features_dict[wav] = {}
            features_dict[wav]['emotion'] = wav.split("-")[2]
            features_dict[wav]['features'] = extract_features_opensmile_LLD(wav)
    with open(out_file, 'w') as out:
        json.dump(features_dict, out, sort_keys=True, ident=4)


def extract_features_opensmile_LLD(file):
    signal, sampling_rate = audiofile.read(file, always_2d=True,)
    smile = opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.LowLevelDescriptors,)
    features_LLDs = smile.process_signal(signal, sampling_rate)
    smile = opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.Functionals,)
    features_Functionals = smile.process_signal(signal, sampling_rate)


def extract_features_opensmile_Functionals(audio):
    signal, sampling_rate = audiofile.read(audio, always_2d=True,) # the audio data should always be represented as a 2-dimensional array.
    smile = opensmile.Smile(
        feature_set="/Users/xuyg/anaconda3/envs/pytorch_env/lib/python3.1/site-packages/opensmile/core/config/egemaps/v02_mfcc/eGeMAPSv02.conf",
        feature_level='func',)
    features_functionals = smile.process_signal(signal, sampling_rate)

    return features_functionals.to_dict('list')

features = extract_features("0061006025_m_00.wav")
#extract_features_opensmile()
#features = extract_features_opensmile_LLD()

#print(extract_features("0061006025_m_00.wav"))

print(extract_features_opensmile_Functionals("0061006025_m_00.wav"))