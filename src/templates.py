"""
Letter Template Definitions for Mode 1 Tracing.
Each letter is defined as a list of strokes.
Each stroke is a list of normalized (x, y) coordinates.
Coordinates are mapped from 0.0 to 1.0, representing a bounding box.
"""

from typing import List, Tuple

# Type alias: Stroke is a list of points, Letter is a list of Strokes
Stroke = List[Tuple[float, float]]
LetterTemplate = List[Stroke]

# Define 26 uppercase letters
LETTERS: dict[str, LetterTemplate] = {
    'A': [
        [(0.5, 0.1), (0.2, 0.9)],
        [(0.5, 0.1), (0.8, 0.9)],
        [(0.35, 0.5), (0.65, 0.5)]
    ],
    'B': [
        [(0.25, 0.1), (0.25, 0.9)],
        [(0.25, 0.1), (0.6, 0.1), (0.75, 0.2), (0.75, 0.4), (0.6, 0.5), (0.25, 0.5)],
        [(0.25, 0.5), (0.65, 0.5), (0.8, 0.7), (0.8, 0.8), (0.65, 0.9), (0.25, 0.9)]
    ],
    'C': [
        [(0.75, 0.2), (0.6, 0.1), (0.3, 0.1), (0.2, 0.3), (0.2, 0.7), (0.3, 0.9), (0.6, 0.9), (0.75, 0.8)]
    ],
    'D': [
        [(0.25, 0.1), (0.25, 0.9)],
        [(0.25, 0.1), (0.6, 0.1), (0.8, 0.3), (0.8, 0.7), (0.6, 0.9), (0.25, 0.9)]
    ],
    'E': [
        [(0.25, 0.1), (0.25, 0.9)],
        [(0.25, 0.1), (0.75, 0.1)],
        [(0.25, 0.5), (0.65, 0.5)],
        [(0.25, 0.9), (0.75, 0.9)]
    ],
    'F': [
        [(0.25, 0.1), (0.25, 0.9)],
        [(0.25, 0.1), (0.75, 0.1)],
        [(0.25, 0.5), (0.65, 0.5)]
    ],
    'G': [
        [(0.75, 0.2), (0.6, 0.1), (0.3, 0.1), (0.2, 0.3), (0.2, 0.7), (0.3, 0.9), (0.6, 0.9), (0.75, 0.8), (0.75, 0.5), (0.5, 0.5)]
    ],
    'H': [
        [(0.25, 0.1), (0.25, 0.9)],
        [(0.75, 0.1), (0.75, 0.9)],
        [(0.25, 0.5), (0.75, 0.5)]
    ],
    'I': [
        [(0.5, 0.1), (0.5, 0.9)],
        [(0.3, 0.1), (0.7, 0.1)],
        [(0.3, 0.9), (0.7, 0.9)]
    ],
    'J': [
        [(0.7, 0.1), (0.7, 0.7), (0.6, 0.9), (0.4, 0.9), (0.3, 0.8), (0.3, 0.6)],
        [(0.4, 0.1), (0.8, 0.1)]
    ],
    'K': [
        [(0.25, 0.1), (0.25, 0.9)],
        [(0.75, 0.1), (0.25, 0.5)],
        [(0.35, 0.4), (0.75, 0.9)]
    ],
    'L': [
        [(0.25, 0.1), (0.25, 0.9)],
        [(0.25, 0.9), (0.75, 0.9)]
    ],
    'M': [
        [(0.2, 0.9), (0.2, 0.1)],
        [(0.2, 0.1), (0.5, 0.5)],
        [(0.5, 0.5), (0.8, 0.1)],
        [(0.8, 0.1), (0.8, 0.9)]
    ],
    'N': [
        [(0.25, 0.9), (0.25, 0.1)],
        [(0.25, 0.1), (0.75, 0.9)],
        [(0.75, 0.9), (0.75, 0.1)]
    ],
    'O': [
        [(0.5, 0.1), (0.3, 0.15), (0.2, 0.35), (0.2, 0.65), (0.3, 0.85), (0.5, 0.9), (0.7, 0.85), (0.8, 0.65), (0.8, 0.35), (0.7, 0.15), (0.5, 0.1)]
    ],
    'P': [
        [(0.25, 0.1), (0.25, 0.9)],
        [(0.25, 0.1), (0.6, 0.1), (0.75, 0.2), (0.75, 0.4), (0.6, 0.5), (0.25, 0.5)]
    ],
    'Q': [
        [(0.5, 0.1), (0.3, 0.15), (0.2, 0.35), (0.2, 0.65), (0.3, 0.85), (0.5, 0.9), (0.7, 0.85), (0.8, 0.65), (0.8, 0.35), (0.7, 0.15), (0.5, 0.1)],
        [(0.6, 0.7), (0.85, 0.95)]
    ],
    'R': [
        [(0.25, 0.1), (0.25, 0.9)],
        [(0.25, 0.1), (0.6, 0.1), (0.75, 0.2), (0.75, 0.4), (0.6, 0.5), (0.25, 0.5)],
        [(0.45, 0.5), (0.75, 0.9)]
    ],
    'S': [
        [(0.75, 0.25), (0.6, 0.1), (0.4, 0.1), (0.25, 0.25), (0.25, 0.4), (0.4, 0.5), (0.6, 0.5), (0.75, 0.6), (0.75, 0.75), (0.6, 0.9), (0.4, 0.9), (0.25, 0.75)]
    ],
    'T': [
        [(0.5, 0.1), (0.5, 0.9)],
        [(0.2, 0.1), (0.8, 0.1)]
    ],
    'U': [
        [(0.25, 0.1), (0.25, 0.7), (0.35, 0.9), (0.65, 0.9), (0.75, 0.7), (0.75, 0.1)]
    ],
    'V': [
        [(0.2, 0.1), (0.5, 0.9)],
        [(0.5, 0.9), (0.8, 0.1)]
    ],
    'W': [
        [(0.15, 0.1), (0.3, 0.9)],
        [(0.3, 0.9), (0.5, 0.5)],
        [(0.5, 0.5), (0.7, 0.9)],
        [(0.7, 0.9), (0.85, 0.1)]
    ],
    'X': [
        [(0.25, 0.1), (0.75, 0.9)],
        [(0.75, 0.1), (0.25, 0.9)]
    ],
    'Y': [
        [(0.2, 0.1), (0.5, 0.5)],
        [(0.8, 0.1), (0.5, 0.5)],
        [(0.5, 0.5), (0.5, 0.9)]
    ],
    'Z': [
        [(0.25, 0.1), (0.75, 0.1)],
        [(0.75, 0.1), (0.25, 0.9)],
        [(0.25, 0.9), (0.75, 0.9)]
    ]
}

def smooth_stroke(stroke: Stroke, iterations: int = 3) -> Stroke:
    """Applies Chaikin's corner-cutting algorithm to smooth sharp corners into perfect curves."""
    if len(stroke) < 3:
        return stroke
    for _ in range(iterations):
        new_stroke = [stroke[0]]
        for i in range(len(stroke) - 1):
            p0 = stroke[i]
            p1 = stroke[i+1]
            new_stroke.append((0.75 * p0[0] + 0.25 * p1[0], 0.75 * p0[1] + 0.25 * p1[1]))
            new_stroke.append((0.25 * p0[0] + 0.75 * p1[0], 0.25 * p0[1] + 0.75 * p1[1]))
        new_stroke.append(stroke[-1])
        stroke = new_stroke
    return stroke

def get_template(letter: str) -> LetterTemplate:
    """Returns the template strokes for a given uppercase letter."""
    char = letter.upper()
    template = LETTERS.get(char, LETTERS['A'])
    
    # Letters that are meant to be perfectly curved
    curved_letters = {'C', 'G', 'J', 'O', 'S', 'U', 'Q'}
    
    processed_template = []
    for i, stroke in enumerate(template):
        # Selectively smooth strokes based on the letter
        if char in curved_letters:
            processed_template.append(smooth_stroke(stroke, iterations=4))
        elif char == 'B' and i > 0:
            processed_template.append(smooth_stroke(stroke, iterations=3))
        elif char == 'D' and i == 1:
            processed_template.append(smooth_stroke(stroke, iterations=4))
        elif char == 'P' and i == 1:
            processed_template.append(smooth_stroke(stroke, iterations=3))
        elif char == 'R' and i == 1:
            processed_template.append(smooth_stroke(stroke, iterations=3))
        else:
            processed_template.append(stroke)
            
    return processed_template
