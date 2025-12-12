from typing import Dict, List, Tuple
import random
import time
import copy
import numpy as np

from models.puzzle import KenKenPuzzle
from algorithms.backtracking import BacktrackingSolver


class CulturalAlgorithmSolver:
    """
    Cultural Algorithm solver built for reliability across 1x1 to 8x8 grids.
    Fitness hits 1.0 only when every cage is satisfied.
    """

    def __init__(self, population_size=120, generations=1200, mutation_rate=0.18):
        self.base_population_size = population_size
        self.base_generations = generations
        self.base_mutation_rate = mutation_rate

        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.restarts = 1
        self.time_budget_seconds: float = 0.0

        self.fitness_history: List[float] = []
        self.best_fitness_history: List[float] = []

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def solve(self, puzzle: KenKenPuzzle) -> Tuple[bool, Dict]:
        self._reset_histories()
        start_time = time.time()

        # Parameter schedule by size (no timeouts to avoid early termination)
        self._tune_parameters(puzzle.size)

        # Trivial shortcut
        if puzzle.size == 1:
            puzzle.grid[0, 0] = 1
            return True, self._get_performance_metrics(puzzle, True, 1.0, start_time)

        # Multi-restart for tough grids (size >= 7)
        runs = self.restarts
        best_overall = None
        best_overall_fit = -1.0
        start_overall = time.time()

        for _ in range(runs):
            population = self._initialize_population(puzzle)
            belief_space = self._initialize_belief_space(puzzle)
            cage_cache = self._build_cage_cache(puzzle)

            best_individual = population[0].copy()
            best_fitness = self._calculate_fitness(best_individual, cage_cache)
            stagnation = 0

            for gen in range(self.generations):
                # Evaluate population
                fitness_scores = [self._calculate_fitness(ind, cage_cache) for ind in population]

                gen_best_idx = int(np.argmax(fitness_scores))
                gen_best_fit = fitness_scores[gen_best_idx]
                if gen_best_fit > best_fitness:
                    best_fitness = gen_best_fit
                    best_individual = population[gen_best_idx].copy()
                    stagnation = 0
                else:
                    stagnation += 1

                # Track history
                self.fitness_history.append(float(np.mean(fitness_scores)))
                self.best_fitness_history.append(best_fitness)

                # Success check
                if best_fitness >= 1.0:
                    break

                # Time budget check
                if self.time_budget_seconds and (time.time() - start_overall) > self.time_budget_seconds:
                    break

                # Update belief space
                belief_space = self._update_belief_space(population, fitness_scores, belief_space)

                # Create next generation with elitism
                new_population: List[np.ndarray] = []
                elite_count = min(3, len(population))
                sorted_idx = np.argsort(fitness_scores)
                for i in range(elite_count):
                    new_population.append(population[sorted_idx[-(i + 1)]].copy())

                # Fill rest
                while len(new_population) < self.population_size:
                    p1 = self._tournament_selection(population, fitness_scores)
                    p2 = self._tournament_selection(population, fitness_scores)
                    c1, c2 = self._crossover(p1, p2, puzzle)

                    c1 = self._smart_mutate(c1, puzzle, belief_space, self.mutation_rate, cage_cache)
                    c2 = self._smart_mutate(c2, puzzle, belief_space, self.mutation_rate, cage_cache)

                    c1 = self._repair_rows_and_cols(c1)
                    c2 = self._repair_rows_and_cols(c2)

                    new_population.extend([c1, c2])

                # Stagnation reseed: replace worst ~15% with fresh Latin squares
                stagnation_threshold = max(50, self.generations // 10)
                if stagnation > stagnation_threshold:
                    replace_count = max(2, self.population_size // 6)
                    for i in range(replace_count):
                        target_idx = elite_count + i
                        if target_idx < len(new_population):
                            new_population[target_idx] = self._generate_latin_square(puzzle.size)
                    stagnation = max(0, stagnation - stagnation_threshold // 2)
                
                # Periodic reseed for large puzzles to maintain diversity
                if puzzle.size >= 7 and (gen + 1) % 150 == 0 and best_fitness < 0.92:
                    replace_count = max(2, self.population_size // 12)
                    for i in range(replace_count):
                        target_idx = elite_count + i
                        if target_idx < len(new_population):
                            new_population[target_idx] = self._generate_latin_square(puzzle.size)

                # Local hill climb on best individual when stagnating
                if stagnation > stagnation_threshold // 2 and best_fitness > 0.7:
                    improved = self._hill_climb(best_individual.copy(), cage_cache, puzzle)
                    if improved is not None:
                        new_fit = self._calculate_fitness(improved, cage_cache)
                        if new_fit > best_fitness:
                            best_fitness = new_fit
                            best_individual = improved.copy()
                            stagnation = 0

                population = new_population[: self.population_size]

            if best_fitness > best_overall_fit:
                best_overall_fit = best_fitness
                best_overall = best_individual.copy()

            if best_overall_fit >= 1.0:
                break

        success = best_overall_fit >= 1.0
        if success and best_overall is not None:
            puzzle.grid = best_overall

        return success, self._get_performance_metrics(puzzle, success, best_overall_fit, start_time, best_overall)

    # ------------------------------------------------------------------ #
    # Parameter tuning and init
    # ------------------------------------------------------------------ #
    def _reset_histories(self):
        self.fitness_history = []
        self.best_fitness_history = []

    def _tune_parameters(self, size: int):
        # Conservative, size-specific parameters aimed at correctness first
        if size <= 1:
            self.population_size = 10
            self.generations = 50
            self.mutation_rate = 0.05
        elif size == 2:
            self.population_size = 30
            self.generations = 200
            self.mutation_rate = 0.1
        elif size == 3:
            self.population_size = 60
            self.generations = 500
            self.mutation_rate = 0.14
        elif size == 4:
            self.population_size = 90
            self.generations = 900
            self.mutation_rate = 0.16
        elif size == 5:
            self.population_size = 140
            self.generations = 1400
            self.mutation_rate = 0.2
        elif size == 6:
            self.population_size = 200
            self.generations = 2200
            self.mutation_rate = 0.24
        elif size == 7:
            self.population_size = 220
            self.generations = 2600
            self.mutation_rate = 0.32
            self.restarts = 3
            self.time_budget_seconds = 12
        else:  # size >= 8
            self.population_size = 260
            self.generations = 3200
            self.mutation_rate = 0.34
            self.restarts = 3
            self.time_budget_seconds = 18

    def _initialize_population(self, puzzle: KenKenPuzzle) -> List[np.ndarray]:
        return [self._generate_latin_square(puzzle.size) for _ in range(self.population_size)]

    def _generate_latin_square(self, size: int) -> np.ndarray:
        base = list(range(1, size + 1))
        random.shuffle(base)
        square = []
        for i in range(size):
            row = base[i:] + base[:i]
            square.append(row)
        arr = np.array(square)
        np.random.shuffle(arr)  # shuffle rows
        arr = arr.T
        np.random.shuffle(arr)  # shuffle cols
        arr = arr.T
        return arr

    # ------------------------------------------------------------------ #
    # Fitness and cage evaluation
    # ------------------------------------------------------------------ #
    def _calculate_fitness(self, individual: np.ndarray, cage_cache: List[Dict]) -> float:
        cage_matches = 0
        total_cages = len(cage_cache)
        for cage in cage_cache:
            if self._is_cage_satisfied(individual, cage):
                cage_matches += 1

        if total_cages == 0:
            return 1.0

        cage_score = cage_matches / total_cages
        if cage_score >= 1.0:
            return 1.0

        latin_score = self._latin_consistency_score(individual)
        return (0.85 * cage_score) + (0.15 * latin_score)

    def _build_cage_cache(self, puzzle: KenKenPuzzle) -> List[Dict]:
        return [
            {"cells": tuple(cage["cells"]), "operation": cage["operation"], "target": cage["target"]}
            for cage in puzzle.cages
        ]

    def _is_cage_satisfied(self, individual: np.ndarray, cage: Dict) -> bool:
        values = [individual[r, c] for r, c in cage["cells"]]
        op = cage["operation"]
        target = cage["target"]

        if op == "+":
            return sum(values) == target
        if op == "×":
            product = 1
            for v in values:
                product *= v
            return product == target
        if op == "-":
            if len(values) != 2:
                return False
            v_sorted = sorted(values, reverse=True)
            return v_sorted[0] - v_sorted[1] == target
        if op == "÷":
            if len(values) != 2:
                return False
            v_sorted = sorted(values, reverse=True)
            big, small = v_sorted[0], v_sorted[1]
            return small != 0 and big % small == 0 and big // small == target
        # Single cell cage
        return values[0] == target

    def _latin_consistency_score(self, individual: np.ndarray) -> float:
        size = individual.shape[0]
        row_dups = sum(size - len(np.unique(row)) for row in individual)
        col_dups = sum(size - len(np.unique(col)) for col in individual.T)
        total_slots = size * size
        penalty = (row_dups + col_dups) / (2 * total_slots)
        return max(0.0, 1.0 - penalty)

    def _repair_rows_and_cols(self, individual: np.ndarray) -> np.ndarray:
        """Repair rows then columns to push grid toward Latin square."""
        size = individual.shape[0]

        # Repair rows
        for r in range(size):
            row = individual[r, :]
            counts = np.bincount(row, minlength=size + 1)
            missing = [v for v in range(1, size + 1) if counts[v] == 0]
            if not missing:
                continue
            dup_positions = [(r, c) for c, v in enumerate(row) if counts[v] > 1]
            random.shuffle(dup_positions)
            for (_, c) in dup_positions:
                if not missing:
                    break
                individual[r, c] = missing.pop()

        # Repair columns
        size = individual.shape[0]
        for c in range(size):
            col = individual[:, c]
            counts = np.bincount(col, minlength=size + 1)
            missing = [v for v in range(1, size + 1) if counts[v] == 0]
            if not missing:
                continue
            dup_positions = [(r, c) for r, v in enumerate(col) if counts[v] > 1]
            random.shuffle(dup_positions)
            for (r, _) in dup_positions:
                if not missing:
                    break
                individual[r, c] = missing.pop()
        return individual

    def _hill_climb(self, individual: np.ndarray, cage_cache: List[Dict], puzzle: KenKenPuzzle) -> np.ndarray:
        """Small local search to improve best individual."""
        best = individual.copy()
        best_fit = self._calculate_fitness(best, cage_cache)
        size = puzzle.size

        # Try limited swaps in rows and columns
        attempts = min(30, size * 4)
        for _ in range(attempts):
            cand = best.copy()
            if random.random() < 0.5:
                # row swap
                r = random.randint(0, size - 1)
                c1, c2 = random.sample(range(size), 2)
                cand[r, c1], cand[r, c2] = cand[r, c2], cand[r, c1]
            else:
                # column swap
                c = random.randint(0, size - 1)
                r1, r2 = random.sample(range(size), 2)
                cand[r1, c], cand[r2, c] = cand[r2, c], cand[r1, c]

            cand = self._repair_rows_and_cols(cand)
            fit = self._calculate_fitness(cand, cage_cache)
            if fit > best_fit:
                best_fit = fit
                best = cand
                if best_fit >= 1.0:
                    break

        return best if best_fit > self._calculate_fitness(individual, cage_cache) else None

    # ------------------------------------------------------------------ #
    # Belief space, selection, crossover, mutation
    # ------------------------------------------------------------------ #
    def _initialize_belief_space(self, puzzle: KenKenPuzzle) -> Dict:
        return {
            "best_individuals": [],
            "cell_preferences": np.zeros((puzzle.size, puzzle.size, puzzle.size)),
        }

    def _update_belief_space(self, population, fitness_scores, belief_space):
        top_count = max(1, len(population) // 10)
        top_indices = np.argsort(fitness_scores)[-top_count:]
        belief_space["best_individuals"] = [population[i].copy() for i in top_indices]
        belief_space["cell_preferences"].fill(0)

        for idx in top_indices:
            ind = population[idx]
            for r in range(ind.shape[0]):
                for c in range(ind.shape[1]):
                    belief_space["cell_preferences"][r, c, ind[r, c] - 1] += 1
        return belief_space

    def _tournament_selection(self, population, fitness_scores, size=3):
        idxs = random.sample(range(len(population)), size)
        best_idx = max(idxs, key=lambda i: fitness_scores[i])
        return population[best_idx].copy()

    def _crossover(self, p1, p2, puzzle):
        point = random.randint(1, puzzle.size - 1)
        c1 = np.vstack([p1[:point], p2[point:]])
        c2 = np.vstack([p2[:point], p1[point:]])
        return c1, c2

    def _smart_mutate(
        self,
        individual: np.ndarray,
        puzzle: KenKenPuzzle,
        belief_space: Dict,
        rate: float,
        cage_cache: List[Dict],
    ) -> np.ndarray:
        if random.random() > rate:
            return individual

        size = puzzle.size
        # Identify invalid cages
        invalid = [c for c in cage_cache if not self._is_cage_satisfied(individual, c)]

        # Choose row or column mutation
        use_col = size >= 6 and random.random() < 0.25
        if use_col:
            target_col = random.randint(0, size - 1)
            if invalid and random.random() < 0.6:
                cell = random.choice(random.choice(invalid)["cells"])
                target_col = cell[1]
            r1, r2 = random.sample(range(size), 2)
            if random.random() < 0.3:
                prefs = belief_space["cell_preferences"][:, target_col]
                if np.sum(prefs) > 0:
                    best_row = int(np.argmax(np.sum(prefs, axis=1)))
                    r2 = best_row
            individual[r1, target_col], individual[r2, target_col] = (
                individual[r2, target_col],
                individual[r1, target_col],
            )
        else:
            target_row = random.randint(0, size - 1)
            if invalid and random.random() < 0.7:
                cell = random.choice(random.choice(invalid)["cells"])
                target_row = cell[0]
            c1, c2 = random.sample(range(size), 2)
            if random.random() < 0.3:
                prefs = belief_space["cell_preferences"][target_row, c1]
                if np.sum(prefs) > 0:
                    best_val = int(np.argmax(prefs) + 1)
                    locs = np.where(individual[target_row] == best_val)[0]
                    if len(locs) > 0:
                        c2 = int(locs[0])
            individual[target_row, c1], individual[target_row, c2] = (
                individual[target_row, c2],
                individual[target_row, c1],
            )
        return individual

    # ------------------------------------------------------------------ #
    # Metrics
    # ------------------------------------------------------------------ #
    def _get_performance_metrics(self, puzzle, success, best_fitness, start_time, best_candidate=None):
        return {
            "solved": success,
            "execution_time": time.time() - start_time,
            "best_fitness": best_fitness,
            "generations": len(self.fitness_history),
            "fitness_history": self.fitness_history,
            "best_fitness_history": self.best_fitness_history,
            "solution": puzzle.grid.copy() if success else None,
            "best_candidate": best_candidate.copy() if best_candidate is not None else None,
        }


class HybridKenKenSolver:
    """
    Hybrid solver: run Cultural Algorithm to get close, then Backtracking to finish.
    Uses intelligent handoff strategies for larger puzzles (6x6+).
    """

    def __init__(self):
        self.ca_solver = CulturalAlgorithmSolver()
        self.bt_solver = BacktrackingSolver()

    def solve(self, puzzle: KenKenPuzzle) -> Dict:
        start_time = time.time()
        
        # Phase 1: Cultural Algorithm
        ca_puzzle = KenKenPuzzle(puzzle.size)
        ca_puzzle.cages = copy.deepcopy(puzzle.cages)
        
        ca_success, ca_metrics = self.ca_solver.solve(ca_puzzle)
        ca_solution = ca_metrics.get("solution")
        ca_fitness = ca_metrics.get("best_fitness", 0.0)
        ca_best = ca_metrics.get("best_candidate")
        
        # If CA solved it completely, we're done
        if ca_success and ca_solution is not None:
            puzzle.grid = ca_solution.copy()
            return {
                "solved": True,
                "execution_time": ca_metrics["execution_time"],
                "phase": "CA-only",
                "best_fitness": ca_fitness,
                "ca_metrics": ca_metrics,
                "backtracking_metrics": None,
                "solution": ca_solution.copy(),
                "hybrid": True,
            }
        
        # Phase 2: Prepare multiple start grids for backtracking, try best-first
        candidates: List[np.ndarray] = []
        if puzzle.size >= 7:
            grid = self._prepare_smart_start(ca_puzzle, ca_solution, ca_fitness)
            candidates.append(grid)
        if ca_solution is not None:
            candidates.append(ca_solution.copy())
        if ca_best is not None:
            candidates.append(ca_best.copy())
        # Always include an empty grid fallback
        candidates.append(np.zeros((puzzle.size, puzzle.size), dtype=int))
        
        bt_success = False
        bt_metrics = {}
        for grid in candidates:
            bt_puzzle = KenKenPuzzle(puzzle.size)
            bt_puzzle.cages = copy.deepcopy(puzzle.cages)
            bt_puzzle.grid = grid
            success, metrics = self.bt_solver.solve(bt_puzzle)
            if success:
                bt_success = True
                bt_metrics = metrics
                puzzle.grid = metrics["solution"].copy()
                break
            # keep the best attempt if none succeed
            if not bt_metrics or metrics.get("steps", 0) > bt_metrics.get("steps", 0):
                bt_metrics = metrics
        
        total_time = time.time() - start_time
        
        # Combine metrics for GUI compatibility
        result = {
            "solved": bt_success,
            "execution_time": total_time,
            "phase": "CA+BT" if ca_solution is not None else "BT-only",
            "best_fitness": ca_fitness,
            "ca_metrics": ca_metrics,
            "backtracking_metrics": bt_metrics,
            "solution": bt_metrics.get("solution"),
            "hybrid": True,
        }
        
        # Add CA generations for GUI display
        if ca_metrics.get("generations"):
            result["generations"] = ca_metrics["generations"]
        
        # Add backtracking steps if available
        if bt_metrics.get("steps"):
            result["steps"] = bt_metrics["steps"]
        
        return result
    
    def _prepare_smart_start(self, ca_puzzle: KenKenPuzzle, ca_solution: np.ndarray, ca_fitness: float) -> np.ndarray:
        """
        For 7x7+ puzzles, intelligently prepare starting grid for backtracking.
        Keeps cells from cages that are satisfied, clears problematic ones.
        """
        if ca_solution is None or ca_fitness < 0.7:
            return np.zeros((ca_puzzle.size, ca_puzzle.size), dtype=int)
        
        # Start with CA's solution
        start_grid = ca_solution.copy()
        
        # Identify satisfied cages and keep their cells
        satisfied_cages = []
        for cage in ca_puzzle.cages:
            values = [ca_solution[r, c] for r, c in cage["cells"]]
            if self._is_cage_satisfied_direct(values, cage["operation"], cage["target"]):
                satisfied_cages.append(set(cage["cells"]))
        
        # Find cells that are in satisfied cages
        keep_cells = set()
        for cage_set in satisfied_cages:
            keep_cells.update(cage_set)
        
        # Clear cells that are problematic (not in satisfied cages)
        # But preserve row/col uniqueness where possible
        for r in range(ca_puzzle.size):
            for c in range(ca_puzzle.size):
                if (r, c) not in keep_cells:
                    # Check if this cell conflicts with kept cells in same row/col
                    row_conflict = any(start_grid[r, c] == start_grid[r, kc] for kr, kc in keep_cells if kr == r)
                    col_conflict = any(start_grid[r, c] == start_grid[kr, c] for kr, kc in keep_cells if kc == c)
                    
                    if row_conflict or col_conflict:
                        start_grid[r, c] = 0
        
        return start_grid
    
    def _is_cage_satisfied_direct(self, values: List[int], operation: str, target: int) -> bool:
        """Check if cage values satisfy the constraint"""
        if operation == "+":
            return sum(values) == target
        elif operation == "×":
            product = 1
            for v in values:
                product *= v
            return product == target
        elif operation == "-":
            if len(values) != 2:
                return False
            v_sorted = sorted(values, reverse=True)
            return v_sorted[0] - v_sorted[1] == target
        elif operation == "÷":
            if len(values) != 2:
                return False
            v_sorted = sorted(values, reverse=True)
            big, small = v_sorted[0], v_sorted[1]
            return small != 0 and big % small == 0 and big // small == target
        else:
            return values[0] == target