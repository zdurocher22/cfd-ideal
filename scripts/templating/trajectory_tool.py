import pandas as pd
import numpy as np
from scipy.interpolate import interp1d

# Read data from Excel
file_path = "US3D_RAMC_trajectory.xlsx"
df = pd.read_excel(file_path, sheet_name="traj")

# Extract columns
t = df['t'].values
h = df['h'].values
alpha = df['alpha'].values
v = df['v'].values

# Create new uniformly spaced time array
t_min = t.min()
t_max = t.max()
dt_new = 5  # Hardcoded time spacing (seconds)
t_new = np.arange(t_min, t_max, dt_new)

# Linear interpolation
f_h = interp1d(t, h, kind='linear')
f_alpha = interp1d(t, alpha, kind='linear')
f_v = interp1d(t, v, kind='linear')

h_new = f_h(t_new)
alpha_new = f_alpha(t_new)
v_new = f_v(t_new)

# Create new dataframe
df_interp = pd.DataFrame({
    't': t_new,
    'h': h_new,
    'alpha': alpha_new,
    'v': v_new
})

# Write to new sheet
with pd.ExcelWriter(file_path, engine='openpyxl', mode='a', if_sheet_exists='replace') as writer:
    df_interp.to_excel(writer, sheet_name='traj_interp', index=False)

print("Interpolation complete. Data written to 'traj_interp' sheet.")