import csv
from nltk import FreqDist
from nltk.tokenize import RegexpTokenizer

SENTENCES = "fra_news_2022_1M-sentences.txt"   # change to the exact name of your unzipped file
WORDLIST = "wordlist.csv"
OUTFILE = "results.csv"

# keep hyphenated words (week-end) together; split at apostrophes (l'email -> l, email)
tokenizer = RegexpTokenizer(r"\w+(?:-\w+)*")

fd = FreqDist()
sentences = []
with open(SENTENCES, encoding="utf-8") as f:
    for line in f:
        parts = line.rstrip("\n").split("\t", 1)
        if len(parts) == 2:
            sentences.append(parts[1].lower())

phrase_counts = {}
for s in sentences:
    fd.update(tokenizer.tokenize(s))
total_tokens = fd.N()

def count_forms(forms):
    total = 0
    for form in forms.split("|"):
        form = form.strip().lower()
        if not form:
            continue
        if " " in form:                       # multi-word term: search the sentence text
            total += sum(s.count(form) for s in sentences)
        else:
            total += fd[form]
    return total

rows = []
with open(WORDLIST, newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        a = count_forms(row["search_forms"])
        alt = count_forms(row["alt_forms"])
        rows.append({
            "word": row["word"], "domain": row["domain"],
            "anglicism_count": a, "anglicism_per_million": round(a / total_tokens * 1e6, 2),
            "alternative_count": alt, "alternative_per_million": round(alt / total_tokens * 1e6, 2),
            "notes": row["notes"],
        })

with open(OUTFILE, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader(); w.writerows(rows)

print("total tokens:", total_tokens)
for domain in sorted({r["domain"] for r in rows}):
    group = [r for r in rows if r["domain"] == domain]
    print(domain, "words:", len(group),
          "total per million:", round(sum(r["anglicism_per_million"] for r in group), 2))

def show(form, n=10):
    """Print up to n sentences containing the form, to check hits by eye."""
    shown = 0
    for s in sentences:
        if form.lower() in s:
            print("-", s); shown += 1
            if shown >= n: break
