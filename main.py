# max_grammar_tool_with_plagiarism.py
import language_tool_python
from textblob import TextBlob
import re
import sys
import nltk
from nltk.corpus import wordnet
from readability import Readability
from spellchecker import SpellChecker
import requests
from googlesearch import search

# Download required NLTK data
nltk.download('punkt', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)

# Initialize tools
tool = language_tool_python.LanguageTool('en-US')
spell = SpellChecker()

def spell_check(text):
    misspelled = spell.unknown(text.split())
    corrections = {word: spell.correction(word) for word in misspelled}
    return corrections

def grammar_check(text):
    matches = tool.check(text)
    issues = []
    for match in matches:
        issues.append({
            "message": match.message,
            "context": match.context,
            "suggestions": match.replacements,
            "offset": match.offset,
            "error_length": match.errorLength,
            "rule_id": match.ruleId
        })
    return issues

def readability_score(text):
    r = Readability(text)
    try:
        flesch = r.flesch()
        return {
            "Flesch Reading Ease": flesch.score,
            "Reading Level": flesch.grade_level
        }
    except:
        return {"error": "Text too short for readability analysis."}

def synonym_suggestions(text):
    words = re.findall(r'\b\w+\b', text)
    suggestions = {}
    for word in words:
        syns = wordnet.synsets(word)
        lemmas = set()
        for syn in syns:
            for lemma in syn.lemmas():
                lemmas.add(lemma.name())
        if lemmas:
            suggestions[word] = list(lemmas)[:5]  # Top 5 synonyms
    return suggestions

def sentiment_analysis(text):
    blob = TextBlob(text)
    return {
        "polarity": blob.sentiment.polarity,
        "subjectivity": blob.sentiment.subjectivity
    }

def plagiarism_check(text, max_results=3):
    """
    Checks each sentence of the text on the web using Google search
    Returns links that may contain similar text.
    """
    sentences = nltk.sent_tokenize(text)
    plagiarism_links = {}
    for sentence in sentences:
        if len(sentence) < 20:  # skip very short sentences
            continue
        query = f'"{sentence}"'  # exact match search
        results = []
        try:
            for url in search(query, num_results=max_results):
                results.append(url)
        except Exception as e:
            results.append(f"Error searching: {e}")
        if results:
            plagiarism_links[sentence] = results
    return plagiarism_links

def analyze_text(text):
    print("\n=== SPELL CHECK ===")
    spelling = spell_check(text)
    if spelling:
        for word, correction in spelling.items():
            print(f"{word} -> {correction}")
    else:
        print("No spelling errors found.")

    print("\n=== GRAMMAR CHECK ===")
    grammar_issues = grammar_check(text)
    if grammar_issues:
        for issue in grammar_issues:
            print(f"[{issue['rule_id']}] {issue['message']}")
            print(f"Context: {issue['context']}")
            print(f"Suggestions: {issue['suggestions']}\n")
    else:
        print("No grammar issues found.")

    print("\n=== READABILITY ===")
    readability = readability_score(text)
    for key, value in readability.items():
        print(f"{key}: {value}")

    print("\n=== SYNONYM SUGGESTIONS ===")
    synonyms = synonym_suggestions(text)
    for word, syns in synonyms.items():
        print(f"{word}: {syns}")

    print("\n=== SENTIMENT ANALYSIS ===")
    sentiment = sentiment_analysis(text)
    for key, value in sentiment.items():
        print(f"{key}: {value}")

    print("\n=== PLAGIARISM CHECK ===")
    plagiarism = plagiarism_check(text)
    if plagiarism:
        for sentence, links in plagiarism.items():
            print(f"\nSentence: {sentence}")
            print("Possible matches found at:")
            for link in links:
                print(f" - {link}")
    else:
        print("No potential plagiarism found.")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        input_text = " ".join(sys.argv[1:])
    else:
        input_text = input("Enter your text to analyze: ")

    analyze_text(input_text)
