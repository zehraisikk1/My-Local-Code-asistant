import os
import json
import re
from typing import List, Dict, Any, Set
from utils.file_utils import get_project_files, SUPPORTED_EXTENSIONS
from chunking.parser_factory import get_parser_for_file

class CodebaseAnalyzer:
    def __init__(self, project_dir: str):
        self.project_dir = project_dir
        self.files = get_project_files(project_dir)

    def generate_statistics(self) -> Dict[str, Any]:
        """
        Generates general codebase statistics such as file count, lines of code,
        language breakdown, functions, classes, and largest files.
        """
        total_files = 0
        for root, dirs, filenames in os.walk(self.project_dir):
            # Exclude directories
            dirs[:] = [d for d in dirs if d not in {'.git', 'node_modules', 'dist', 'build', '.next', 'venv', '.idea', '__pycache__'}]
            total_files += len(filenames)

        supported_files = len(self.files)
        total_loc = 0
        lang_stats: Dict[str, Dict[str, Any]] = {}
        largest_files = []
        total_functions = 0
        total_classes = 0

        # Map file extensions to languages for UI display
        from chunking.parser_factory import EXT_TO_LANG

        for file_path in self.files:
            _, ext = os.path.splitext(file_path)
            lang = EXT_TO_LANG.get(ext.lower(), 'Other')
            
            try:
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    content = f.read()
                    
                lines = content.splitlines()
                loc = len(lines)
                total_loc += loc
                
                # Language stats accumulation
                if lang not in lang_stats:
                    lang_stats[lang] = {"files": 0, "loc": 0}
                lang_stats[lang]["files"] += 1
                lang_stats[lang]["loc"] += loc
                
                # Tracking largest files
                rel_path = os.path.relpath(file_path, self.project_dir)
                largest_files.append({"path": rel_path, "loc": loc, "language": lang})
                
                # Count functions and classes by parsing
                parser = get_parser_for_file(file_path)
                # Avoid loading full parser list in memory or writing nested dependencies,
                # just do quick count from parser output
                chunks = parser.parse(content, rel_path)
                
                funcs_in_file = set()
                classes_in_file = set()
                for chunk in chunks:
                    if chunk.function:
                        funcs_in_file.add(chunk.function)
                    if chunk.class_name:
                        classes_in_file.add(chunk.class_name)
                        
                total_functions += len(funcs_in_file)
                total_classes += len(classes_in_file)
                
            except Exception:
                pass

        # Sort largest files
        largest_files.sort(key=lambda x: x["loc"], reverse=True)
        largest_files = largest_files[:5]

        return {
            "total_files": total_files,
            "supported_files": supported_files,
            "total_lines_of_code": total_loc,
            "languages": lang_stats,
            "largest_files": largest_files,
            "number_of_functions": total_functions,
            "number_of_classes": total_classes
        }

    def infer_architecture(self) -> Dict[str, List[str]]:
        """
        Scans dependencies and imports to infer the frameworks,
        databases, authentication mechanisms, and API patterns in the codebase.
        """
        inferred = {
            "backend": set(),
            "frontend": set(),
            "database": set(),
            "authentication": set(),
            "api_patterns": set()
        }

        # 1. Read configuration/dependency files first
        deps = self._gather_dependencies()

        # Rules based on dependencies (package.json, requirements.txt, etc.)
        dep_rules = {
            "backend": {
                "fastapi": "FastAPI",
                "flask": "Flask",
                "django": "Django",
                "express": "Express (Node.js)",
                "spring": "Spring Boot (Java)",
                "gin": "Gin (Go)",
                "rails": "Ruby on Rails",
                "laravel": "Laravel (PHP)"
            },
            "frontend": {
                "react": "React",
                "vue": "Vue.js",
                "angular": "Angular",
                "svelte": "Svelte",
                "next": "Next.js",
                "nuxt": "Nuxt.js",
                "tailwindcss": "TailwindCSS"
            },
            "database": {
                "pg": "PostgreSQL",
                "postgres": "PostgreSQL",
                "psycopg2": "PostgreSQL",
                "mysql": "MySQL",
                "mongoose": "MongoDB (Mongoose)",
                "mongodb": "MongoDB",
                "sqlite": "SQLite",
                "redis": "Redis",
                "prisma": "Prisma ORM",
                "sequelize": "Sequelize ORM",
                "sqlalchemy": "SQLAlchemy ORM"
            },
            "authentication": {
                "jwt": "JWT (JSON Web Tokens)",
                "jsonwebtoken": "JWT (JSON Web Tokens)",
                "pyjwt": "JWT (JSON Web Tokens)",
                "passport": "Passport Auth",
                "firebase-admin": "Firebase Authentication",
                "next-auth": "NextAuth.js",
                "auth0": "Auth0"
            },
            "api_patterns": {
                "graphql": "GraphQL",
                "apollo": "GraphQL (Apollo)",
                "grpc": "gRPC",
                "socket.io": "WebSockets (Socket.IO)",
                "ws": "WebSockets"
            }
        }

        for category, rules in dep_rules.items():
            for dep, label in rules.items():
                if any(dep in d.lower() for d in deps):
                    inferred[category].add(label)

        # 2. Scan imports and code content for framework keywords (for codebases without requirements.txt / package.json)
        code_keywords = {
            "backend": [
                (r'import\s+FastAPI\b|from\s+fastapi\b', "FastAPI"),
                (r'import\s+Flask\b|from\s+flask\b', "Flask"),
                (r'from\s+django\b', "Django"),
                (r'require\(\s*[\'"]express[\'"]\s*\)|import\s+express\b', "Express (Node.js)"),
                (r'import\s+.*?\bgin\b', "Gin (Go)"),
            ],
            "frontend": [
                (r'import\s+React\b|from\s+[\'"]react[\'"]', "React"),
                (r'import\s+Vue\b|from\s+[\'"]vue[\'"]', "Vue.js"),
                (r'import\s+.*?\bnext/link\b|import\s+.*?\bnext/router\b', "Next.js"),
            ],
            "database": [
                (r'import\s+psycopg2\b|from\s+psycopg2\b', "PostgreSQL"),
                (r'import\s+sqlite3\b|from\s+sqlite3\b', "SQLite"),
                (r'import\s+pymongo\b|from\s+pymongo\b|import\s+mongoose\b', "MongoDB"),
                (r'import\s+redis\b|import\s+ioredis\b', "Redis"),
            ],
            "authentication": [
                (r'import\s+jwt\b|from\s+jwt\b|require\(\s*[\'"]jsonwebtoken[\'"]\s*\)', "JWT (JSON Web Tokens)"),
                (r'passport\.authenticate', "Passport Auth"),
            ],
            "api_patterns": [
                (r'@app\.get\(|@app\.post\(|@router\.get\(|@router\.post\(', "REST API Endpoints"),
                (r'router\.(get|post|put|delete)\(', "REST API Endpoints"),
                (r'graphql\b|ApolloServer\b', "GraphQL"),
                (r'socket\.on\(|io\.on\(', "WebSockets"),
            ]
        }

        # Read top 1500 lines of some key files or sample code files
        sample_files = self.files[:25]  # Limit scanning to first 25 files to preserve CPU/RAM
        for file_path in sample_files:
            try:
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    content = f.read(5000)  # Read first 5KB
                
                for category, rules in code_keywords.items():
                    for pattern, label in rules:
                        if re.search(pattern, content):
                            inferred[category].add(label)
            except Exception:
                pass

        # 3. Default API inference if files have HTTP endpoints or standard router files
        has_routes = any(re.search(r'route|controller|api|endpoints', f.lower()) for f in self.files)
        if has_routes and "REST API Endpoints" not in inferred["api_patterns"]:
            inferred["api_patterns"].add("REST API Endpoints")

        # Convert sets to sorted lists for JSON/UI serialization
        return {k: sorted(list(v)) for k, v in inferred.items()}

    def _gather_dependencies(self) -> Set[str]:
        """Gathers dependencies listed in common configuration files."""
        dependencies = set()

        for file_path in self.files:
            name = os.path.basename(file_path).lower()
            
            # 1. Python requirements.txt
            if name == "requirements.txt":
                try:
                    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                        for line in f:
                            cleaned = line.strip().split('==')[0].split('>=')[0].strip()
                            if cleaned and not cleaned.startswith('#'):
                                dependencies.add(cleaned)
                except Exception:
                    pass
            
            # 2. Node.js package.json
            elif name == "package.json":
                try:
                    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                        data = json.load(f)
                        deps = data.get('dependencies', {})
                        dev_deps = data.get('devDependencies', {})
                        dependencies.update(deps.keys())
                        dependencies.update(dev_deps.keys())
                except Exception:
                    pass

            # 3. Go mod file
            elif name == "go.mod":
                try:
                    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                        for line in f:
                            match = re.search(r'^\s*([a-zA-Z0-9.\-_/]+)\s+v[0-9]', line)
                            if match:
                                dependencies.add(match.group(1))
                except Exception:
                    pass

        return dependencies
