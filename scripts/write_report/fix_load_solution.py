#!/usr/bin/env python3
"""Quick script to fix the load_solution method."""

import re

with open('tecplot_runner.py', 'r') as f:
    content = f.read()

# Replace the old load_solution method with the new one
old_pattern = r'    def load_solution\(self\):.*?raise RuntimeError\(f\'Failed to load Tecplot data: \{e\}\'\)'
new_method = '''    def load_solution(self):
        """Load solution file into Tecplot via macro (works in batch mode)."""
        if not self.fvs_path.exists():
            raise FileNotFoundError(f'{self.fvs_path} not found')
        
        # Ensure Tecplot is ready before using it
        if not _ensure_tecplot_imported():
            raise RuntimeError(f'Tecplot not available: {TECPLOT_ERROR}')
        
        print(f'Loading: {self.fvs_path}')
        try:
            # Use macro-based loading which works reliably in batch/report contexts
            # Use as_posix() to convert to forward slashes (Tecplot accepts these on Windows)
            fvs_path_posix = self.fvs_path.as_posix()
            macro_cmd = f"""$!ReadDataSet  '"{fvs_path_posix}" '
  ReadDataOption = New
  ResetStyle = No
  VarLoadMode = ByName
  AssignStrandIDs = Yes"""
            print("[DEBUG] Calling tp.macro.execute_command...")
            tp.macro.execute_command(macro_cmd)
            print("[DEBUG] Solution loaded successfully")
        except Exception as e:
            # The engine may fail to initialize even though import succeeded
            # This is common in headless/batch environments
            print(f"[DEBUG] load_solution exception details:")
            print(f"[DEBUG] Type: {type(e).__name__}")
            print(f"[DEBUG] Message: {e}")
            print(f"[DEBUG] Traceback:\\n{traceback.format_exc()}")
            raise RuntimeError(f'Failed to load Tecplot data: {e}')'''

content = re.sub(old_pattern, new_method, content, flags=re.DOTALL)

with open('tecplot_runner.py', 'w') as f:
    f.write(content)
    
print('File updated successfully')
