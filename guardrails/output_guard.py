import re
ALLOWED_DOMAINS={'example.org'}
def sanitize(text):
 text=re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b','[EMAIL REDACTED]',text)
 text=re.sub(r'(?<!\d)\d{16}(?!\d)','[CARD REDACTED]',text)
 text=re.sub(r'(?<!\d)[6-9]\d{9}(?!\d)','[PHONE REDACTED]',text)
 def link(m):return m.group(0) if m.group(1).lower() in ALLOWED_DOMAINS else '[LINK REMOVED]'
 return re.sub(r'https?://([A-Za-z0-9.-]+)(?:/[^\s]*)?',link,text)
