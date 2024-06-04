# %% [markdown]
# # Intoxicated Speech Detection: annotation extraction

# %%
import pandas as pd
import json
import os
import re
from pathlib import Path

# %% [markdown]
# ## Getting transcriptions and annotations from json files
# 
# In order to recognize the effect of dialectal speech, which could play an important role in the training data because of the differences between Hoch- und Niederdeutsch, we retrieve the transcriptions from the annotators. We can recognize significant dialectal variance through the differences between the transcriptions by comparing these in specific prompts. In these case we will first compare the reading prompts, since the responses to these are almost guaranteed to be the same among the speakers.
# 
# To explore the data we will first get a subsample of the corpus to test on locally: 2 corresponding to A (1025 and 3028) and NA (2012 and 4077), and 2 corresponding to BY (1025 and 2012) and ¬BY (3028 and 4077). 
# 
# First we look at the prompts to classify them according to Schiel and Kisler (2014).

# %%
# Function for getting all prompts from the .tbl files
def prompts_fetcher(path):
    with open(path, "rb") as f:
        file = list(f.readlines())
        prompts = []
        for line in file:
            prompts.append(line[:-2])
        return prompts

# %% [markdown]
# ### Prompt modalities:
# The prompts are divided in three modalities: reading (adressses, numbers and toungue twisters), instructions (instructions) and spontaneous speech (monologues and dialoges) and these prompts are mixed throughout the session.
# 
# Hypothesis: The accuracy of the intoxicated speech detection varies accross the three modalities. According to Schiel und Kisler the intoxicated spontaneous speech presents slightly more dialect words although the speakers were "restraining themselves".
# 
# The prompt labels are as follows: 

# %%
# Prompt ids according to their modality: A = Alcoholic, NA= Not Alcoholic 

state_A = {
    'READING': {'numbers': ['001', '006', '009', '011', '015'], 'addresses': ['004', '008', '013', '017', '019', '030'], 'tounge': ['003', '007', '012', '016', '020']}, 
    'SPEECH': {'monologue': ['005', '014', '018'], 'dialogue': ['002', '005']},
    'INSTRUCTIONS': {'instructions': ['021', '022', '023', '024', '025', '026', '027', '028', '029']}
    }

state_NA = {
    'READING': {'numbers': ['001', '006', '009', '011', '015', '021', '026', '029', '031', '035'], 'addresses': ['004', '008', '013', '017', '019', '024', '028', '033', '037', '039', '060'], 'tounge': ['003', '007', '012', '016', '020', '023', '027', '032', '036', '040']}, 
    'SPEECH': {'monologue': ['002', '010', '022', '025', '034'], 'dialogue': ['005', '014', '018', '030', '038']},
    'INSTRUCTIONS': {'instructions': ['041', '042', '043', '044', '045', '046', '047', '048', '049', '050', '051', '052', '053', '054', '055', '056', '057', '058', '059']}
    }

# %% [markdown]
# ### Getting annotations and transcriptions
# Following is the code for fetching the paths of the json files through the function get_paths_from_prompts according the intoxication state, modality of prompt and submodality or specific realization of the prompt. The function get_values_from_json is for reading a specific json file with the annotations to return the speaker information (bac and acc) and the transcriptions of the utterances. Finally, the go_through_jsons_for_transcriptions take the list of paths from the get_paths_from_prompts function and calls the get_values_from_json function on each of the paths.
# 

# %%
# Helper function for get_paths_from_promts to get the numbers of the selected modus
def get_numbers_from_modus(state, modus):
    numbers = []
    for submodus in state[modus]:
        numbers.extend(state[modus][submodus])
    return numbers

# Helper function for get_paths_from_promts to get the numbers of the selected modus
def get_numbers_from_submodus(state, modus, submodus):
    numbers = []
    if submodus == 'all':
        for sub in state[modus]:
            numbers.extend(state[modus][sub])
    else:
        numbers = state[modus][submodus]
    return numbers

def get_paths_from_prompts(path, state, modus='ALL', submodus='all', equipment='headset'):
    p = Path(path)
    
    if not p.is_dir():
        raise ValueError(f"The path provided ({path}) is not a valid directory.")
    
    paths = []
    
    headset = "_h_"
    microphone = "_m_"
    
    if equipment.lower() == 'headset':
        equipment = headset
    elif equipment.lower() == 'microphone':
        equipment = microphone
    else:
        raise ValueError("Equipment must be 'headset' or 'microphone'.")
    
    session_pattern = re.compile(r'ses\d{4}')
    
    # Check if the path ends with "ses****"
    if session_pattern.match(p.name):
        # Directly get files for the given path
        for number in get_numbers_from_submodus(state, modus, submodus):
            paths.extend([str(file) for file in p.glob(f"*{number}{equipment}*.json")])
    else:
        # Follow the existing logic
        if state == state_A:
            session_dirs = [d for d in p.iterdir() if d.is_dir() and (d.name.startswith('ses10') or d.name.startswith('ses30'))]
        elif state == state_NA:
            session_dirs = [d for d in p.iterdir() if d.is_dir() and (d.name.startswith('ses20') or d.name.startswith('ses40'))]
        else:
            raise ValueError("state must be state_A or state_NA.")
        
        all_numbers = []
        if modus == 'ALL':
            for m in ['READING', 'SPEECH', 'INSTRUCTIONS']:
                if submodus == 'all':
                    all_numbers.extend(get_numbers_from_modus(state, m))
                else:
                    all_numbers.extend(get_numbers_from_submodus(state, m, submodus))
        else:
            all_numbers = get_numbers_from_submodus(state, modus, submodus)
        
        for session_dir in session_dirs:
            for number in all_numbers:
                paths.extend([str(file) for file in session_dir.glob(f"*{number}{equipment}*.json")])
    
    return paths


# %%
def get_values_from_json(path, tags=['acc', 'bak']):
    # Load JSON data from file
    with open(path, 'r') as file:
        json_data = json.load(file)

    # Get speaker info and transcription from JSON data
    speaker_information = {}
    utterances = []
    
    for level in json_data['levels']:
        for item in level['items']:
            item_values = {}
            for label in item['labels']:
                if label['name'] in tags:
                    item_values[label['name']] = label['value']
                if label['name'] == 'word':
                    utterances.append((label['value'], None))
                if label['name'] == 'cano':
                    if utterances:
                        utterances[-1] = (utterances[-1][0], label['value'])
            if item_values:
                speaker_information[item['id']] = item_values

    return next(iter(speaker_information.values())), utterances

# %%
paths_A_R_n = get_paths_from_prompts('/mount/studenten/arbeitsdaten-studenten1/team-lab-phonetics/2024/data/ALC/', state_A, 'READING', 'numbers')

paths_NA_R_n = get_paths_from_prompts('/mount/studenten/arbeitsdaten-studenten1/team-lab-phonetics/2024/data/ALC', state_NA, 'READING', 'numbers')

# %%
# Function for iterating all json files found with get_files_from_prompt
def go_through_jsons_for_transcriptions(files: list):

    all_transcriptions = []
    for file in files:
        all_transcriptions.append(get_values_from_json(file))
    
    return all_transcriptions

# %% [markdown]
# ### Local exploration of the annotations and transcriptions
# After defining the functions needed to get the annotations and transcriptions, we test them out on the 4 sessions we have locally: 2 corresponding to A (1025 and 3028) and NA (2012 and 4077), and 2 corresponding to BY (1025 and 2012) and ¬BY (3028 and 4077). 

# %%
# We get the 'acc' and 'bak' tags of the sessions 
 
whole_transcriptions_A = go_through_jsons_for_transcriptions(paths_A_R_n)

whole_transcriptions_NA = go_through_jsons_for_transcriptions(paths_NA_R_n)

# %%
# Get transcriptions based on 'acc' for 'modiA', 'READING' and 'numbers'
annotations_and_transcriptions_for_A_R_n = go_through_jsons_for_transcriptions(get_paths_from_prompts('/mount/studenten/arbeitsdaten-studenten1/team-lab-phonetics/2024/data/ALC/', state_A, 'READING', 'numbers'))

transcriptions_BY_A_R_n = []
transcriptions_notBY_A_R_n = []

for i in annotations_and_transcriptions_for_A_R_n:
    if i[0]['acc'] == 'BY':
        for j in i[1]: 
            if j[0] != '#GARBAGE#':
                transcriptions_BY_A_R_n.append(j)
    elif i[0]['acc'] != 'BY':
        for j in i[1]: 
            if j[0] != '#GARBAGE#':
                transcriptions_notBY_A_R_n.append(j)

transcriptions_BY_A_R_n = sorted(transcriptions_BY_A_R_n)
transcriptions_notBY_A_R_n = sorted(transcriptions_notBY_A_R_n)


# %%
# Create DataFrames for each list
df_BY = pd.DataFrame(transcriptions_BY_A_R_n, columns=['word', 'BY_transcription'])
df_notBY = pd.DataFrame(transcriptions_notBY_A_R_n, columns=['word', 'notBY_transcription'])

# Merge DataFrames on the 'word' column using an outer join to include all entries
df_combined = pd.merge(df_BY, df_notBY, on='word', how='outer')

# Print the DataFrame
df_combined

# %%
# Write the DataFrame to a text file
output_path = 'transcriptions.txt'
df_combined.to_csv(output_path, sep='\t', index=False)


