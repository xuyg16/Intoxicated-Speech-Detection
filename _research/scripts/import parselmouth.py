import parselmouth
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