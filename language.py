def extract_target_object(text):
    # Simple regex or rule-based extractor
    text = text.lower()
    if "go to" in text:
        return text.split("go to")[-1].strip()
    return text.strip()


