import gradio as gr
import pickle
import pandas as pd

# Load model data
model_data = pickle.load(open('insurance_model.pkl', 'rb'))
model = model_data['model']
feature_names = model_data['feature_names']

print(f"✅ Loaded model with features: {feature_names}")

def predict_insurance(age, sex, bmi, children, smoker, region):
    
    # Encode categorical features
    sex_map = {"female": 0, "male": 1}
    sex_encoded = sex_map[sex]
    
    smoker_map = {"no": 0, "yes": 1}
    smoker_encoded = smoker_map[smoker]
    
    region_map = {"southwest": 0, "southeast": 1, "northwest": 2, "northeast": 3}
    region_encoded = region_map[region]
    
    # Create DataFrame with EXACT feature names from training
    input_data = pd.DataFrame([[
        age, bmi, children, sex_encoded, smoker_encoded, region_encoded
    ]], columns=feature_names)
    
    try:
        # Predict
        prediction = model.predict(input_data)
        return f"💰 Predicted Insurance Charges: ${prediction[0]:,.2f}"
    except Exception as e:
        return f"❌ Error: {str(e)}"

# Create Gradio interface
demo = gr.Interface(
    fn=predict_insurance,
    inputs=[
        gr.Number(label="Age", value=30, minimum=18, maximum=100),
        gr.Dropdown(choices=["male", "female"], label="Sex", value="male"),
        gr.Number(label="BMI", value=25.0, minimum=10, maximum=60),
        gr.Slider(minimum=0, maximum=5, step=1, label="Children", value=0),
        gr.Dropdown(choices=["yes", "no"], label="Smoker", value="no"),
        gr.Dropdown(choices=["southwest", "southeast", "northwest", "northeast"], 
                   label="Region", value="southwest")
    ],
    outputs=gr.Textbox(label="Prediction Result"),
    title="🏥 Insurance Charges Prediction",
    description="Enter customer information to predict insurance charges",
    examples=[
        [30, "male", 25.0, 0, "no", "southwest"],
        [45, "female", 30.5, 2, "yes", "northeast"],
    ]
)

if __name__ == "__main__":
    demo.launch()