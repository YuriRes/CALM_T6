#!/usr/bin/env python3
"""dec_ineditos, fase 1: baixa candidatos de texto inédito (publicado em 2026) de 4 fontes abertas.

Fontes: Wikinews (en, 2026, até o fechamento em mai/2026), Wikipedia (en, páginas CRIADAS em 2026
no espaço principal, pelo log de criação), Global Voices (feed RSS, conteúdo completo, CC BY) e
The Conversation (feeds Atom, conteúdo completo, CC BY-ND).

Grava os candidatos limpos em <saida>/_saida_bruto/candidatos.jsonl (um por linha: fonte, url, titulo, data,
texto_completo). As respostas brutas ficam em <saida>/_saida_bruto/ (fora da sincronização com a Spark) (cache; dados não confiáveis, só lidos).
Sem GPU. Rodar com: python3 -I baixar.py --saida <pasta>
"""
import argparse
import hashlib
import html
import json
import re
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path

UA = "CALM-research-lab/0.1 (UFG academic project; <EMAIL_CONTATO>) python-urllib"
DATA_MIN = "2026-01-01"
BRUTO = None


def baixar(url, cache=True, pausa=0.25):
    h = hashlib.sha1(url.encode()).hexdigest()[:20]
    f = BRUTO / f"{h}.bin"
    if cache and f.exists():
        return f.read_bytes().decode("utf-8", "replace")
    for tent in range(4):
        try:
            ua = UA if "wiki" in url else "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"
            req = urllib.request.Request(url, headers={"User-Agent": ua})
            with urllib.request.urlopen(req, timeout=40) as r:
                b = r.read()
            f.write_bytes(b)
            time.sleep(pausa)
            return b.decode("utf-8", "replace")
        except Exception as e:  # noqa: BLE001
            print(f"  falha ({tent}) {url[:100]}: {e}", file=sys.stderr)
            time.sleep(2 + 3 * tent)
    return None


def api(base, **params):
    params.setdefault("format", "json")
    params.setdefault("formatversion", "2")
    url = base + "?" + urllib.parse.urlencode(params)
    t = baixar(url)
    return json.loads(t) if t else None


# ---------------------------------------------------------------- limpeza
def norm(s):
    s = unicodedata.normalize("NFC", s)
    s = s.replace(" ", " ").replace("​", "")
    s = re.sub(r"[ \t\r\f\v]+", " ", s)
    return s.strip()


FIM_SECOES = re.compile(
    r"^(see also|references|external links|notes|sources|further reading|bibliography|related news|"
    r"footnotes|citations|works cited|gallery|filmography|discography|track listing|personnel|"
    r"results|standings|squad|cast|awards and nominations)$", re.I)


def limpar_extrato_wiki(txt, wikinews=False):
    """Texto puro do TextExtracts -> parágrafos de prosa (corta nas seções finais)."""
    pars = []
    for linha in txt.split("\n"):
        l = norm(linha)
        if not l:
            continue
        m = re.match(r"^=+\s*(.*?)\s*=+$", l)
        if m:
            if FIM_SECOES.match(m.group(1).strip()):
                break
            continue  # descarta títulos de seção
        if wikinews and not pars and re.match(
                r"^(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday),? ", l) and len(l.split()) <= 6:
            continue  # linha de data do Wikinews
        if len(l.split()) < 6:  # restos de tabela/legenda
            continue
        if not re.search(r"[.!?\"”’)]$", l):  # linha que não termina como frase (lista/tabela)
            continue
        pars.append(l)
    return pars


class ExtratorHTML(HTMLParser):
    """Pega só parágrafos de prosa (<p>, <blockquote> simples) e pula legendas, figuras, embeds e rodapés."""
    PULAR_TAGS = {"script", "style", "figure", "figcaption", "iframe", "table", "aside", "noscript",
                  "svg", "form", "button", "nav", "header", "footer", "small", "big", "sup"}
    PULAR_CLASSES = ("wp-caption", "gv-rss-footer", "originally-published", "tagline", "twitter",
                     "instagram", "tiktok", "embed", "credit", "caption", "related", "share")

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.pilha = []  # (tag, pular)
        self.pars = []
        self.buf = None

    def _pulando(self):
        return any(p for _, p in self.pilha)

    def handle_starttag(self, tag, attrs):
        if tag in ("br", "img", "hr", "input", "meta", "link", "source", "wbr"):
            if tag == "br" and self.buf is not None:
                self.buf.append(" ")
            return
        cls = (dict(attrs).get("class") or "").lower()
        pular = tag in self.PULAR_TAGS or any(c in cls for c in self.PULAR_CLASSES)
        self.pilha.append((tag, pular))
        if tag == "p" and not self._pulando():
            self.buf = []

    def handle_endtag(self, tag):
        if tag in ("br", "img", "hr", "input", "meta", "link", "source", "wbr"):
            return
        # desempilha até a tag correspondente (HTML mal formado)
        for i in range(len(self.pilha) - 1, -1, -1):
            if self.pilha[i][0] == tag:
                del self.pilha[i:]
                break
        if tag == "p" and self.buf is not None:
            t = norm("".join(self.buf))
            if t:
                self.pars.append(t)
            self.buf = None

    def handle_data(self, data):
        if self.buf is not None and not self._pulando():
            self.buf.append(data)


RUIDO_PAR = re.compile(
    r"^(read more|related:|this article (is|was) (republished|originally)|the post .* appeared first|"
    r"originally published|photo:|image:|screenshot|click here|subscribe|sign up|follow us|"
    r"\[?editor'?s note)", re.I)


def limpar_html(h):
    ex = ExtratorHTML()
    ex.feed(h)
    ex.close()
    out = []
    for p in ex.pars:
        if RUIDO_PAR.match(p) or len(p.split()) < 6:
            continue
        p = re.sub(r"https?://\S+", "", p).strip()
        if p:
            out.append(p)
    return out


STOP = set("the of and to in a is that for it as was with on by be are this at from have an or "
           "which has not but their they its were his been more also can will".split())


def eh_ingles(texto):
    w = re.findall(r"[a-z]+", texto.lower())
    return len(w) > 0 and sum(x in STOP for x in w) / len(w) > 0.22


# ---------------------------------------------------------------- fontes
WN = "https://en.wikinews.org/w/api.php"
WP = "https://en.wikipedia.org/w/api.php"


def primeira_revisao(base, titulo):
    j = api(base, action="query", prop="revisions", titles=titulo, rvdir="newer", rvlimit=1,
            rvprop="timestamp")
    try:
        return j["query"]["pages"][0]["revisions"][0]["timestamp"][:10]
    except Exception:  # noqa: BLE001
        return None


def extrato(base, titulo):
    j = api(base, action="query", prop="extracts|info", explaintext=1, exsectionformat="wiki",
            titles=titulo, redirects=1, inprop="url")
    try:
        p = j["query"]["pages"][0]
        return p.get("extract") or "", p.get("fullurl"), p.get("title")
    except Exception:  # noqa: BLE001
        return "", None, None


def fonte_wikinews(maximo):
    out, cont = [], {}
    while True:
        j = api(WN, action="query", list="categorymembers", cmtitle="Category:Published",
                cmsort="timestamp", cmdir="desc", cmlimit=200, cmprop="title|timestamp", cmnamespace=0, **cont)
        membros = j["query"]["categorymembers"]
        fim = False
        for m in membros:
            if m["timestamp"][:10] < DATA_MIN:
                fim = True
                break
            out.append(m)
        if fim or "continue" not in j:
            break
        cont = j["continue"]
    print(f"wikinews: {len(out)} publicados desde {DATA_MIN}", file=sys.stderr)
    cands = []
    for m in out:
        txt, url, tit = extrato(WN, m["title"])
        pars = limpar_extrato_wiki(txt, wikinews=True)
        if not pars:
            continue
        d = primeira_revisao(WN, m["title"]) or m["timestamp"][:10]
        if d < DATA_MIN:
            continue
        cands.append(dict(fonte="wikinews", url=url, titulo=tit, data=d, pars=pars))
        if len(cands) >= maximo:
            break
    return cands


def fonte_wikipedia(por_mes, meses):
    """Páginas do espaço principal criadas em 2026 (log de criação), espalhadas pelos meses."""
    cands, vistos = [], set()
    for mes in meses:
        ini = f"2026-{mes:02d}-01T00:00:00Z"
        fim_d = f"2026-{mes + 1:02d}-01T00:00:00Z" if mes < 12 else "2026-12-31T23:59:59Z"
        # pega lotes em 3 pontos do mês para espalhar
        titulos = []
        for dia in (3, 12, 21):
            j = api(WP, action="query", list="logevents", letype="create", lenamespace=0,
                    lestart=f"2026-{mes:02d}-{dia:02d}T00:00:00Z", ledir="newer", lelimit=500,
                    leprop="title|timestamp")
            if not j:
                continue
            for e in j["query"]["logevents"]:
                if e["timestamp"] < ini or e["timestamp"] >= fim_d:
                    continue
                t = e["title"]
                if t in vistos or re.match(r"^(List of|Lists of|\d{4}[–-]\d{2,4} |\d{4} in |Timeline)", t):
                    continue
                vistos.add(t)
                titulos.append((t, e["timestamp"][:10]))
        # filtra por tamanho (prop=info em lotes de 50): wikitext >= 7000 bytes, sem redirect
        bons = []
        for i in range(0, len(titulos), 50):
            lote = titulos[i:i + 50]
            j = api(WP, action="query", prop="info|pageprops", titles="|".join(t for t, _ in lote))
            if not j:
                continue
            info = {p["title"]: p for p in j["query"]["pages"]}
            for t, d in lote:
                p = info.get(t)
                if not p or p.get("missing") or p.get("redirect") or "disambiguation" in p.get("pageprops", {}):
                    continue
                if p.get("length", 0) >= 7000:
                    bons.append((t, d, p.get("length")))
        print(f"wikipedia {mes:02d}: {len(titulos)} criadas no lote, {len(bons)} grandes", file=sys.stderr)
        # ordem determinística pseudoaleatória (hash do título)
        bons.sort(key=lambda x: hashlib.sha1(x[0].encode()).hexdigest())
        n = 0
        for t, d, _ in bons:
            if n >= por_mes:
                break
            txt, url, tit = extrato(WP, t)
            pars = limpar_extrato_wiki(txt)
            if sum(len(p.split()) for p in pars) < 400:
                continue
            cands.append(dict(fonte="wikipedia_2026", url=url, titulo=tit, data=d, pars=pars))
            n += 1
    return cands


def fonte_globalvoices(paginas, nome="globalvoices", base="https://globalvoices.org/feed/"):
    cands, vistos = [], set()
    ns = {"content": "http://purl.org/rss/1.0/modules/content/"}
    for pg in paginas:
        t = baixar(f"{base}?paged={pg}")
        if not t:
            continue
        try:
            raiz = ET.fromstring(t.encode("utf-8"))
        except ET.ParseError as e:
            print(f"  gv pág {pg}: XML inválido {e}", file=sys.stderr)
            continue
        for it in raiz.iter("item"):
            url = (it.findtext("link") or "").strip()
            pub = it.findtext("pubDate") or ""
            if url in vistos:
                continue
            m = re.search(r"/(\d{4})/(\d{2})/(\d{2})/", url)
            if m:
                d = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
            else:
                try:
                    from email.utils import parsedate_to_datetime
                    d = parsedate_to_datetime(pub).date().isoformat()
                except Exception:  # noqa: BLE001
                    continue
            if d < DATA_MIN:
                continue
            vistos.add(url)
            corpo = it.findtext("content:encoded", namespaces=ns) or ""
            pars = limpar_html(corpo)
            cands.append(dict(fonte=nome, url=url, titulo=norm(it.findtext("title") or ""),
                              data=d, pars=pars, pubdate=pub))
    print(f"{nome}: {len(cands)} itens de 2026", file=sys.stderr)
    return cands


TC_FEEDS = ["global", "us", "uk", "au", "africa", "ca", "nz"] + [
    f"{ed}/{sec}" for ed in ("us", "uk", "au") for sec in
    ("arts", "business", "education", "environment", "health", "politics", "science", "technology")]


def fonte_conversation():
    cands, vistos = [], set()
    A = "{http://www.w3.org/2005/Atom}"
    for f in TC_FEEDS:
        t = baixar(f"https://theconversation.com/{f}/articles.atom")
        if not t:
            continue
        try:
            raiz = ET.fromstring(t.encode("utf-8"))
        except ET.ParseError as e:
            print(f"  tc {f}: XML inválido {e}", file=sys.stderr)
            continue
        for e in raiz.iter(A + "entry"):
            link = e.find(A + "link")
            url = link.get("href") if link is not None else ""
            d = (e.findtext(A + "published") or "")[:10]
            if not url or url in vistos or d < DATA_MIN:
                continue
            vistos.add(url)
            pars = limpar_html(e.findtext(A + "content") or "")
            cands.append(dict(fonte="theconversation", url=url, titulo=norm(e.findtext(A + "title") or ""),
                              data=d, pars=pars))
    print(f"theconversation: {len(cands)} itens de 2026", file=sys.stderr)
    return cands


def main():
    global BRUTO
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", required=True)
    ap.add_argument("--wp_por_mes", type=int, default=7)
    ap.add_argument("--gv_paginas", default="1,2,3,4,5,8,12,16,20,25,30,40,50,60,70,80,90")
    a = ap.parse_args()
    saida = Path(a.saida)
    BRUTO = saida / "_saida_bruto"
    BRUTO.mkdir(parents=True, exist_ok=True)
    todos = []
    todos += fonte_wikinews(maximo=400)
    todos += fonte_conversation()
    todos += fonte_globalvoices([int(x) for x in a.gv_paginas.split(",")])
    todos += fonte_globalvoices([1, 3, 6, 10, 15, 20, 25, 30, 35, 40, 45, 50], nome="grist",
                                base="https://grist.org/feed/")
    todos += fonte_globalvoices([1, 3, 6, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110], nome="kffhealthnews",
                                base="https://kffhealthnews.org/feed/")
    todos += fonte_wikipedia(a.wp_por_mes, range(1, 12))
    with open(BRUTO / "candidatos.jsonl", "w", encoding="utf-8") as fo:
        for c in todos:
            c["texto_completo"] = "\n\n".join(c.pop("pars"))
            c["ingles"] = eh_ingles(c["texto_completo"])
            fo.write(json.dumps(c, ensure_ascii=False) + "\n")
    from collections import Counter
    print("candidatos por fonte:", Counter(c["fonte"] for c in todos), file=sys.stderr)


if __name__ == "__main__":
    main()
