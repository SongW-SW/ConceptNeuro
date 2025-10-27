import openai
import json

openai_key = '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'
openai.api_key = openai_key

# dataset = "MedMnist"
# classes=['AbdomenCT', 'BreastMRI', 'CXR', 'ChestCT', 'Hand', 'HeadCT']
dataset = "chexpert"
classes = ['Anx', 'OCD', 'Dep', 'PTSD', 'Bipolar', 'Schizo', 'ADHD', 'EatingDisorder', 'DMDD', 'ODD', 'Agoraphobia',
           'Separation', 'Social',
           'Panic', 'Specific Phobia', 'GAD']

classes = [
    "Anxiety Disorders",
    "Obsessive-Compulsive Disorder",
    "Major Depressive Disorder",
    "Post-Traumatic Stress Disorder",
    "Bipolar Disorder",
    "Schizophrenia",
    "Attention-Deficit/Hyperactivity Disorder",
    "Eating Disorders",
    "Disruptive Mood Dysregulation Disorder",
    "Oppositional Defiant Disorder",
    "Agoraphobia",
    "Separation Anxiety Disorder",
    "Social Anxiety Disorder",
    "Panic Disorder",
    "Specific Phobia",
    "Generalized Anxiety Disorder"
]


classes = [
    "Anxiety Disorders",
    "Obsessive-Compulsive Disorder",
    "Attention-Deficit/Hyperactivity Disorder",
    "Oppositional Defiant Disorder",
    "Conduct Disorder",
]




classes2regions={}
classes2regions['Anxiety Disorders'] = ['Amygdala', 'Hippocampus', 'Prefrontal Cortex']
classes2regions['Obsessive-Compulsive Disorder'] = ['Basal Ganglia', 'Orbitofrontal Cortex', 'Anterior Cingulate Cortex']
classes2regions['Major Depressive Disorder'] = ['Amygdala', 'Hippocampus', 'Prefrontal Cortex']
classes2regions['Post-Traumatic Stress Disorder'] = ['Amygdala', 'Hippocampus', 'Prefrontal Cortex']
classes2regions['Bipolar Disorder'] = ['Amygdala', 'Hippocampus', 'Prefrontal Cortex']
classes2regions['Schizophrenia'] = ['Hippocampus', 'Prefrontal Cortex', 'Temporal Cortex']
classes2regions['Attention-Deficit/Hyperactivity Disorder'] = ['Prefrontal Cortex', 'Basal Ganglia']
classes2regions['Eating Disorders'] = ['Amygdala', 'Hippocampus', 'Prefrontal Cortex']
classes2regions['Disruptive Mood Dysregulation Disorder'] = ['Amygdala', 'Hippocampus', 'Prefrontal Cortex']
classes2regions['Oppositional Defiant Disorder'] = ['Amygdala', 'Hippocampus', 'Prefrontal Cortex']
classes2regions['Agoraphobia'] = ['Amygdala', 'Hippocampus', 'Prefrontal Cortex']
classes2regions['Separation Anxiety Disorder'] = ['Amygdala', 'Hippocampus', 'Prefrontal Cortex']
classes2regions['Social Anxiety Disorder'] = ['Amygdala', 'Hippocampus', 'Prefrontal Cortex']
classes2regions['Panic Disorder'] = ['Amygdala', 'Hippocampus', 'Prefrontal Cortex']
classes2regions['Specific Phobia'] = ['Amygdala', 'Hippocampus', 'Prefrontal Cortex']
classes2regions['Generalized Anxiety Disorder'] = ['Amygdala', 'Hippocampus', 'Prefrontal Cortex']

classes2terms={}
classes2terms['Anxiety Disorders'] = ['amygdala', 'prefrontal', 'insula', 'cingulate', 'thalamus', 'occipital', 'brainstem', 'somatization', 'dlpfc', 'orbitofrontal', 'left', 'acc', 'right', 'hippocampus', 'fa', 'fusiform gyrus', 'memory', 'precuneus', 'parahippocampal', 'motion', 'ofc', 'hope', 'frontal', 'task']
classes2terms['Oppositional Defiant Disorder']=['reward', 'fa', 'cerebellum', 'white matter', 'tensor', 'matter', 'occipital', 'precuneus', 'white', 'cingulate', 'prefrontal', 'insula', 'frontal', 'motion', 'striatum', 'superior', 'right', 'motor', 'inferior', 'left', 'orbitofrontal', 'task', 'striatal', 'somatization']
classes2terms['Attention-Deficit/Hyperactivity Disorder']=['cerebellum', 'precuneus', 'cingulate', 'occipital', 'insula', 'prefrontal', 'frontal', 'motor', 'inferior', 'right', 'striatal', 'superior', 'default', 'left', 'orbitofrontal', 'motion', 'task', 'reward', 'acc', 'sensorimotor', 'caudate', 'lobe', 'working memory', 'thalamus']
classes2terms['Obsessive-Compulsive Disorder'] = [ "thalamus", "cingulate", "frontal", "ofc", "fa", "occipital", "insula", "striatal", "white matter", "right", "left", "cerebellum", "acc", "anterior", "orbitofrontal", "tensor", "stg", "nucleus", "superior", "task", "lobe", "matter", "basal ganglia" ]
classes2terms['Conduct Disorder']=['insula', 'dmn', 'fusiform', 'matter', 'occipital', 'precuneus', 'fusiform gyrus', 'thalamus', 'prefrontal', 'cingulate', 'sma', 'orbitofrontal', 'motion', 'amygdala', 'ofc', 'frontal', 'anterior', 'brainstem', 'cerebellum', 'default', 'right', 'superior', 'motor', 'default mode']








prompt = (
    "List the most important features for recognizing something as a \"goldfish\":\n\n"
    "-bright orange color\n"
    "-a small, round body\n"
    "-a long, flowing tail\n"
    "-a small mouth\n"
    "-orange fins\n\n"
    "List the most important features for recognizing something as a \"beerglass\":\n\n"
    "-a tall, cylindrical shape\n"
    "-clear or translucent color\n"
    "-opening at the top\n"
    "-a sturdy base\n"
    "-a handle\n\n"
    "Now following the above pattern, you need to list the most important visual features of brain images for diagnosing a patient as \"{}\". You should be specific in generating these features that are related to single regions. You should make each feature very concise and clear, and each feature should be separated by a new line. You should not include any other information or explanation, just the features.\n\n"
    "You should make sure the genreated concepts are not **fractional anisotropy (FA)** measures.\n"
    "You should make sure the genreated concepts are derived **only** to functional connectivity.\n"
    "The generated concepts are related to at least one of the following:{}"
)

feature_dict = {}



for i, label in enumerate(classes):
    feature_dict[label] = set()
    print("\n", i, label)
    for _ in range(3):
        response = openai.ChatCompletion.create(model="gpt-4.1", #"gpt-4-1106-preview",  # "gpt-3.5-turbo"
                                                messages=[{"role": "user", "content": prompt.format(label, ' '.join(classes2terms[label]))}])
        features = response['choices'][0]['message']['content']
        #     features = response.choices[0]["text"]
        features = features.split("\n-")
        features = [feat.replace("\n", "") for feat in features]
        features = [feat.strip() for feat in features]
        features = [feat for feat in features if len(feat) > 0]
        features = set(features)
        feature_dict[label].update(features)
    feature_dict[label] = sorted(list(feature_dict[label]))

json_object = json.dumps(feature_dict, indent=4)
savepath = "./"

json.dump(feature_dict, open(savepath + "features_final_gpt4.1.json", "w"))
