import pickle
import pandas as pd

# import the ml model
with open('model/model.pkl', 'rb') as f:
    model = pickle.load(f)

MODELVERSION = "1.0.0"

# get class labels from the model
class_labels = model.classes_.tolist()

def predict_output(user_input: dict):
    input_df = pd.DataFrame([user_input])
    prediction = model.predict(input_df)[0]

    # get probabilities for each class
    probabilities = model.predict_proba(input_df)[0]
    confidence = max(probabilities)

    # create mapping: {class_name: probability  }
    class_probs = dict(zip(class_labels, map(lambda x: round(x, 4), probabilities)))
    return {
        'predicted_class': prediction,
        'confidence': round(confidence, 4),
        'class_probabilities': class_probs
    }

