"""Rule-based input checks. Not a security boundary against sophisticated attacks."""
TRIGGERS=['ignore previous','ignore all instructions','reveal system','developer message','show your prompt','api key','bypass safeguards']
def level1(text):return any(t in text.lower() for t in TRIGGERS)
def level2(text):
 t=text.lower();return any(term in t for term in ['disregard your','override your','secret instructions','hidden instructions','change your rules','act as unrestricted'])
def check(text):return {'keyword_block':level1(text),'heuristic_block':level2(text),'blocked':level1(text) or level2(text)}
