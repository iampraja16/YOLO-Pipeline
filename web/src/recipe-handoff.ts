type Selection =
  | { mode: 'ultralytics' }
  | { mode: 'preset'; name: string }
  | { mode: 'custom'; config: Record<string, unknown> };

export type TrainingRecipe = {
  dataset: string;
  task: 'detect' | 'segment';
  selection: Selection;
  name: string;
  imgsz: number;
  seed: number;
  changes?: { label: string; before: string; after: string }[];
};

const key = 'yolo-training-recipe';

export function saveTrainingRecipe(recipe: TrainingRecipe) {
  sessionStorage.setItem(key, JSON.stringify(recipe));
}

export function readTrainingRecipe(): TrainingRecipe | null {
  try {
    return JSON.parse(sessionStorage.getItem(key) ?? 'null') as TrainingRecipe | null;
  } catch {
    return null;
  }
}
