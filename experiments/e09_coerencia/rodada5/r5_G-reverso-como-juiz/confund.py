"""Confundidores superficiais de um texto mostrado ao juiz (comuns à análise N0 e ao gabarito do lote novo)."""
import re


def palavras(t):
    return t.split()


def rep4(t):
    w = [x.lower() for x in palavras(t)]
    vistos, rep, tot = set(), 0, 0
    for i in range(len(w) - 3):
        g = tuple(w[i:i + 4]); rep += g in vistos; vistos.add(g); tot += 1
    return rep / max(tot, 1)


def rep_car(t, n=10):
    """fração de n-gramas de caracteres repetidos (subpalavra; pega repetição sem fronteira de palavra)."""
    s = re.sub(r"\s+", " ", t.lower())
    vistos, rep, tot = set(), 0, 0
    for i in range(len(s) - n + 1):
        g = s[i:i + n]; rep += g in vistos; vistos.add(g); tot += 1
    return rep / max(tot, 1)


def feats(t):
    n = max(len(t), 1)
    w = palavras(t)
    tt = len(re.findall(r"\bthe the\b", t.lower()))
    return {"rep4": rep4(t), "rep_car10": rep_car(t), "frac_digitos": sum(c.isdigit() for c in t) / n,
            "frac_pontuacao": sum((not c.isalnum()) and (not c.isspace()) for c in t) / n,
            "n_palavras": len(w), "the_the_100p": 100 * tt / max(len(w), 1),
            "frac_nao_ascii": sum(ord(c) > 127 for c in t) / n}


NOMES = ["rep4", "rep_car10", "frac_digitos", "frac_pontuacao", "n_palavras", "the_the_100p", "frac_nao_ascii"]
