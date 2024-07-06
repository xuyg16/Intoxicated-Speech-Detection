
class BinaryConfig(object):
    # path to the train data file
    train_json = "/mount/studenten/arbeitsdaten-studenten1/team-lab-phonetics/2024/student_directories/VV/intoxicated-speech-detection/dataset/Functionals_train_30_withBak.json" # before: train

    # path to the test/validation data file
    test_json = "/mount/studenten/arbeitsdaten-studenten1/team-lab-phonetics/2024/student_directories/VV/intoxicated-speech-detection/dataset/Functionals_valid_30_withBak.json" # before dev

    NUM_EPOCHS = 200 # best 40
    BATCH_SIZE = 8 # best 8
    HIDDEN_UNITS = 16 # best 16
    LEARNING_RATE = 0.0001 # best with 0.001: 68.70 



class MulticlassConfig(object):
     # path to the train data file
    train_json = "/mount/studenten/arbeitsdaten-studenten1/team-lab-phonetics/2024/student_directories/Mandarin/intoxicated-speech-detection/dataset_functionals/Functionals_train_30_withBak.json"

    # path to the test/validation data file
    test_json = "/mount/studenten/arbeitsdaten-studenten1/team-lab-phonetics/2024/student_directories/Mandarin/intoxicated-speech-detection/dataset_functionals/Functionals_valid_30_withBak.json"

    NUM_EPOCHS = 300
    BATCH_SIZE = 32
    HIDDEN_UNITS = 100
    LEARNING_RATE = 0.001
