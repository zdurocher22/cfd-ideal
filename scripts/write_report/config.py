"""
config.py

Load and validate YAML configuration for CFD report generation.
"""

from pathlib import Path
from typing import Any, Dict, Optional
import yaml


class ConfigLoader:
    """Load and validate YAML configuration files."""
    
    DEFAULT_CONFIG = {
        'run': {
            'name': 'CFD Run',
            'case_dir': '.',
        },
        'files': {
            'input_path': 'input.inp',
            'case_seed_path': 'case_seed.yaml',
            'grid_metrics_path': 'grid_metrics.json',
            'wvars_path': 'wvars.dat',
            'fvs_path': 'fvs.dat',
            'convergence_path': 'convergence.dat',
        },
        'plotting': {
            'wall_variables': [],
            'contours': [],
        },
        'report': {
            'include_sections': [
                'grid_overview',
                'convergence',
                'wall_variables',
                'line_profiles',
                'field_contours',
                'summary_stats',
            ],
            'output_dir': './reports/',
        },
    }
    
    def __init__(self, config_path: Optional[Path] = None):
        """
        Initialize config loader.
        
        Args:
            config_path: Path to YAML config file.
                        If None, uses default config.
        """
        self.config_path = Path(config_path) if config_path else None
        self.config = self.DEFAULT_CONFIG.copy()
        
        if self.config_path and self.config_path.exists():
            self._load_yaml()
        elif config_path:
            raise FileNotFoundError(f'Config file not found: {config_path}')
    
    def _load_yaml(self):
        """Load and merge YAML config with defaults."""
        with open(self.config_path) as f:
            user_config = yaml.safe_load(f) or {}
        
        # Deep merge: user config overrides defaults
        self.config = self._merge_dicts(self.DEFAULT_CONFIG, user_config)
    
    @staticmethod
    def _merge_dicts(base: Dict, override: Dict) -> Dict:
        """Recursively merge override dict into base dict."""
        result = base.copy()
        for key, value in override.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = ConfigLoader._merge_dicts(result[key], value)
            else:
                result[key] = value
        return result
    
    def get(self, *keys, default=None) -> Any:
        """
        Get config value using nested keys.
        
        Usage:
            config.get('run', 'name')        # → 'CFD Run'
            config.get('files', 'wvars_path') # → 'wvars.dat'
            config.get('unknown', 'key', default='fallback')
        """
        value = self.config
        try:
            for key in keys:
                value = value[key]
            return value
        except (KeyError, TypeError):
            return default
    
    def resolve_case_dir(self) -> Path:
        """
        Resolve case directory to absolute path.
        
        When case_dir is '.', resolves relative to the config file location.
        """
        case_dir = self.get('run', 'case_dir', default='.')
        case_path = Path(case_dir).expanduser()
        
        # If case_dir is relative and we have a config file, resolve relative to config file
        if not case_path.is_absolute() and self.config_path:
            config_dir = self.config_path.resolve().parent
            case_path = config_dir / case_path
        
        return case_path.resolve()
    
    def resolve_file_path(self, file_key: str) -> Path:
        """
        Resolve a file path relative to case directory.
        
        Args:
            file_key: key in config['files'], e.g., 'wvars_path'
            
        Returns:
            Absolute Path to file
        """
        case_dir = self.resolve_case_dir()
        filename = self.get('files', file_key)
        return case_dir / filename
    
    def to_dict(self) -> Dict:
        """Return full config as dict."""
        return self.config.copy()