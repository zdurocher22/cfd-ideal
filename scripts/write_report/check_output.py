import json

notebook_path = r"C:\Users\zduro\cfd_locl\cases\first_test_inviscid\processed_results\CFD_Report_20260626_183611.ipynb"

with open(notebook_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

problematic = []
for i, cell in enumerate(nb['cells']):
    cell_text = ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']
    for j, char in enumerate(cell_text):
        try:
            char.encode('ascii')
        except UnicodeEncodeError:
            problematic.append((i, char, repr(char)))

if problematic:
    print(f"Found {len(problematic)} problematic characters:")
    for cell_idx, char, char_repr in problematic[:20]:  # Show first 20
        print(f"  Cell {cell_idx}: {char_repr}")
else:
    print("No problematic Unicode found!")