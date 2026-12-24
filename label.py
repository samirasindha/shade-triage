import csv, os, sys, textwrap

FILE = sys.argv[1] if len(sys.argv) > 1 else "data/dev_to_label.csv"
FIELDS = ["id", "rating", "text", "relevant", "depth", "undertone", "oxidizes"]
DEPTH = {"1": "too_light", "2": "too_dark", "3": "good", "4": "not_mentioned"}
UNDER = {"1": "too_warm", "2": "too_cool", "3": "ashy", "4": "good", "5": "not_mentioned"}

class Quit(Exception): pass
class Undo(Exception): pass

rows = list(csv.DictReader(open(FILE, newline="")))

def save():
    tmp = FILE + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, FILE)

def ask(prompt, opts):
    while True:
        a = input(prompt).strip().lower()
        if a == "q": raise Quit
        if a == "u": raise Undo
        if a in opts: return a
        print("   options:", ", ".join(opts), "  (u = undo last, q = quit)")

history = []
while True:
    todo = [k for k, r in enumerate(rows) if not r["relevant"]]
    if not todo:
        print("All done with", FILE)
        break
    k = todo[0]
    r = rows[k]
    os.system("clear")
    print(f"[{len(rows) - len(todo)}/{len(rows)} done]   id {r['id']}   {r['rating']} stars\n")
    print(textwrap.fill(r["text"], 90), "\n")
    try:
        ans = {"relevant": "yes" if ask("Foundation SHADE review? [y/n] ", ["y", "n"]) == "y" else "no",
               "depth": "", "undertone": "", "oxidizes": ""}
        if ans["relevant"] == "yes":
            ans["depth"] = DEPTH[ask("Depth:  1 too light  2 too dark  3 good  4 not mentioned  > ", list(DEPTH))]
            ans["undertone"] = UNDER[ask("Undertone:  1 too warm  2 too cool  3 ashy  4 good  5 not mentioned  > ", list(UNDER))]
            ans["oxidizes"] = "yes" if ask("Oxidizes? [y/n] ", ["y", "n"]) == "y" else "no"
        r.update(ans)
        history.append(k)
        save()
    except Quit:
        save()
        print("\nSaved. Run the same command to pick up where you left off.")
        break
    except Undo:
        if history:
            j = history.pop()
            for f in ["relevant", "depth", "undertone", "oxidizes"]:
                rows[j][f] = ""
            save()
