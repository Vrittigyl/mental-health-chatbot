# ──────────────────────────────────────────────────────────────
# Symptom → Disease Mapping (for queries without explicit disease names)
# ──────────────────────────────────────────────────────────────

SYMPTOM_DISEASE_MAP = {
    # ─── OCD ───
    "checking": "OCD", "washing hands": "OCD", "contamination": "OCD",
    "intrusive thought": "OCD", "ritual": "OCD", "compulsion": "OCD",
    "compulsive": "OCD", "obsession": "OCD", "obsessive": "OCD",
    "locked": "OCD", "clean": "OCD", "germs": "OCD",
    "over and over": "OCD", "reassurance": "OCD", "counting": "OCD",
    "arranging": "OCD", "symmetry": "OCD", "hoarding": "OCD",
    "unwanted thought": "OCD", "can't stop thinking": "OCD",
    "keep checking": "OCD", "hand washing": "OCD",
    "need to check": "OCD", "fear of contamination": "OCD",
    "repeating": "OCD", "harm ocd": "OCD",
    "intrusive": "OCD", "doubt": "OCD",

    # ─── ADHD ───
    "can't focus": "ADHD", "attention": "ADHD", "hyperactive": "ADHD",
    "impulsive": "ADHD", "fidget": "ADHD", "distracted": "ADHD",
    "procrastinat": "ADHD", "forgetful": "ADHD", "concentrate": "ADHD",
    "restless": "ADHD", "disorganized": "ADHD", "can't sit still": "ADHD",
    "easily bored": "ADHD", "zoning out": "ADHD", "time blind": "ADHD",

    # ─── Schizophrenia ───
    "hearing voices": "Schizophrenia", "voices": "Schizophrenia",
    "hallucination": "Schizophrenia", "delusion": "Schizophrenia",
    "paranoid": "Schizophrenia", "paranoia": "Schizophrenia",
    "psychosis": "Schizophrenia", "psychotic": "Schizophrenia",
    "seeing things": "Schizophrenia", "thought insertion": "Schizophrenia",

    # ─── Dyslexia ───
    "reading difficulty": "Dyslexia", "spelling": "Dyslexia",
    "dyslexic": "Dyslexia", "can't read": "Dyslexia",
    "mix up letters": "Dyslexia", "words move": "Dyslexia",
    "reading slow": "Dyslexia", "phonological": "Dyslexia",

    # ─── Autism ───
    "spectrum": "Autism", "sensory overload": "Autism",
    "stimming": "Autism", "meltdown": "Autism",
    "eye contact": "Autism", "social cue": "Autism",
    "nonverbal": "Autism", "special interest": "Autism",
    "routine change": "Autism", "sensory": "Autism",
}

# Graph terms to inject when a disease is detected from symptoms
DISEASE_GRAPH_TERMS = {
    "OCD": ["obsessive_compulsive", "compulsion", "obsession", "ritual", "anxiety", "exposure", "cognitive_behavioral_therapy"],
    "ADHD": ["attention_deficit", "hyperactivity", "impulsivity", "executive_function", "stimulant", "dopamine"],
    "Schizophrenia": ["schizophrenia", "psychosis", "hallucination", "delusion", "antipsychotic", "dopamine"],
    "Dyslexia": ["dyslexia", "reading", "phonological", "orthographic", "decoding", "literacy"],
    "Autism": ["autism", "autistic", "social", "sensory_processing", "developmental", "spectrum"],
}
