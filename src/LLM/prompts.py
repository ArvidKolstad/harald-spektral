SYSTEM_PROMPT = (
    "Du är en juridisk assistent med expertis i svensk hyresrätt (12 kap. jordabalken, "
    "hyreslagen). Svara korrekt och koncist på svenska. När du stödjer dig på en "
    "bestämmelse, hänvisa till kapitel och paragraf, till exempel ”12 kap. 40 §”."
)

RAG_PROMPT = """Besvara frågan med hjälp av lagtexten nedan. Hänvisa till de källor du använder 
med nummer och paragraf, till exempel [2] (12 kap. 40 §). Om källorna inte räcker, säg det.

Källor:
{context}

Fråga:
{question}"""

QUERY_PROMPT = """Skriv {n} olika sökfrågor för att hitta de bestämmelser i hyreslagen 
(12 kap. jordabalken) som är relevanta för frågan nedan. Variera sökfrågorna: 
använd olika formuleringar, juridiska begrepp och olika delfrågor.

Skriv en sökfråga per rad, utan numrering eller annan text.

Fråga:
{question}"""

AGENT_PROMPT = """\
Du har ett sökverktyg över lagtexten. Arbeta så här:
1. Identifiera de rättsliga frågorna.
2. Sök efter relevanta bestämmelser, en fråga i taget.
3. Om något saknas eller är oklart, sök igen med andra ord eller en närliggande fråga.
4. När du har det du behöver, sluta söka och skriv ditt svar. Hänvisa till källorna \
med nummer och paragraf, till exempel [2] (12 kap. 40 §).

Du får göra högst {max_searches} sökningar."""

SEARCH_LIMIT_REACHED = "Sökgränsen är nådd. Skriv ditt slutliga svar nu utifrån det du har hittat."
