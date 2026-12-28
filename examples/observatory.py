"""Small, fictional history used in the example and the graph replay."""
from ingra import Memory

QUESTION = "Where did I put the spare key for the observatory dome?"
MESSAGES = [
    "I volunteered to help at the observatory this spring.",
    "Would you like to plan a tour?",
    "We will start with the big telescope on the main floor.",
    "I can draft a short introduction to the telescope.",
    "The spare key for the observatory dome is in the blue atlas on the library desk.",
    "I'll remember where you left it.",
    "I need an idea for a rainy night at the observatory.",
    "Try a workshop on reading star maps.",
    "What can visitors see through binoculars in winter?",
    "The Pleiades are a good starting point.",
    "The tour begins at dusk on Friday. We have eight guests.",
    "I'll put the visitor count on the tour checklist.",
    "Please add pencils, chairs and red flashlights to that checklist.",
    "Done. I included supplies for all eight guests.",
    "I borrowed a camera to photograph the moon.",
    "A tripod will help keep the images sharp.",
    "We repaired the motor that rotates the dome last Tuesday.",
    "I'll add that repair to the maintenance log.",
    "Our guide will meet the group outside the library.",
    "I'll use the library entrance as the meeting point.",
    "Can you help me plan a snack for the visitors?",
    "A tray of apples and cups of hot chocolate would work.",
    "Friday's forecast finally looks clear.",
    "Enjoy the stars!",
]


def history():
    graph = Memory(budget=320)
    for i, message in enumerate(MESSAGES):
        session = i // 4 + 1
        graph.add(i, message, session, f"2025-03-{session:02d}", "assistant" if i % 2 else "user")
    return graph


if __name__ == "__main__":
    graph = history()
    text, info = graph.read(QUESTION)
    print(QUESTION)
    print(text)
    print("Selected part IDs", info["chosen"])
