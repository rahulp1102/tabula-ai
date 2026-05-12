import os
from groq import Groq

def generate_executive_summary(metrics_df, top_features, baseline_delta, problem_type):
    """
    Generate an executive summary using Groq's API.
    """
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        return "Error: GROQ_API_KEY environment variable is missing."
        
    client = Groq(api_key=api_key)
    
    prompt = f"""
    You are an expert Data Scientist. Write a concise, 2-3 paragraph executive summary for a non-technical stakeholder explaining the results of a machine learning workflow.
    
    Context:
    - Problem Type: {problem_type}
    - Baseline Delta (improvement over dummy model): {baseline_delta}
    - Top Important Features (if available): {', '.join(top_features) if top_features else 'Not available'}
    
    Metrics Table:
    {metrics_df.to_string(index=False)}
    
    Please provide an analysis covering:
    1. Overall performance vs baseline. Let them know if it's promising.
    2. A brief note on any potential overfitting (comparing train vs test scores).
    3. How the top features seem to be driving the model (intuitively).
    
    Keep it professional, engaging, and easy to understand. Do not use markdown headers, just plain text paragraphs.
    """
    
    try:
        chat_completion = client.chat.completions.create(
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful and expert data scientist."
                },
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            model="llama-3.1-8b-instant",
            temperature=0.3,
            max_tokens=600,
        )
        return chat_completion.choices[0].message.content
    except Exception as e:
        return f"Error interacting with GenAI API: {e}"
