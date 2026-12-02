import csv, json, urllib.request

BASE = "https://raw.githubusercontent.com/liafacom/faquad/master/data/"

for split in ("train", "dev"):
    urllib.request.urlretrieve(BASE + split + ".json", split + ".json")
    with open(split + ".json", encoding="utf-8") as f:
        data = json.load(f)["data"]

    total = 0
    with open(split + ".csv", "w", newline="", encoding="utf-8-sig") as out:
        w = csv.writer(out)
        w.writerow(["id", "titulo", "contexto", "pergunta", "respostas"])
        for artigo in data:
            for p in artigo["paragraphs"]:
                for qa in p["qas"]:
                    respostas = " | ".join(a["text"] for a in qa["answers"])
                    w.writerow([qa["id"], artigo.get("title", ""),
                                p["context"], qa["question"], respostas])
                    total += 1
    print(split, total, "perguntas")