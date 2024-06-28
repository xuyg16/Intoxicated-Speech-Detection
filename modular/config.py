
class BinaryConfig(object):
    # path to the train data file
    train_json = "/mount/studenten/arbeitsdaten-studenten1/team-lab-phonetics/2024/student_directories/Mandarin/intoxicated-speech-detection/dataset_functionals/train.json"

    # path to the test/validation data file
    test_json = "/mount/studenten/arbeitsdaten-studenten1/team-lab-phonetics/2024/student_directories/Mandarin/intoxicated-speech-detection/dataset_functionals/dev.json"

    NUM_EPOCHS = 50 # before: 50
    BATCH_SIZE = 32
    HIDDEN_UNITS = 16 # before: 100
    LEARNING_RATE = 0.001



class MulticlassConfig(object):
     # path to the train data file
    train_json = "/mount/studenten/arbeitsdaten-studenten1/team-lab-phonetics/2024/student_directories/Mandarin/intoxicated-speech-detection/dataset_functionals/Functionals_train_30_withBak.json"

    # path to the test/validation data file
    test_json = "/mount/studenten/arbeitsdaten-studenten1/team-lab-phonetics/2024/student_directories/Mandarin/intoxicated-speech-detection/dataset_functionals/Functionals_valid_30_withBak.json"

<<<<<<< HEAD
    NUM_EPOCHS = 300
    BATCH_SIZE = 32
    HIDDEN_UNITS = 100
    LEARNING_RATE = 0.001
=======
    NUM_EPOCHS = 30 # before: 50
    BATCH_SIZE = 32
    HIDDEN_UNITS = 16 # before: 100 
    LEARNING_RATE = 0.0001
>>>>>>> refs/remotes/origin/model/Functionals
