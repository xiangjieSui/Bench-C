"""
Sample selection based on semantic similarity for the Bench-C testbed.

This module implements the RefactoredSampleSelection class for selecting
discriminative question samples based on combined image and text semantic similarity.
"""

import csv
import os
import pickle
import sys
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

import clip
from sentence_transformers import SentenceTransformer


# ---------------------------------------------------------------------------
# RefactoredSampleSelection
# ---------------------------------------------------------------------------

class RefactoredSampleSelection:
    """
    Select discriminative samples using combined image and text semantic similarity.

    The selection algorithm greedily picks samples that are most different from
    already-selected samples based on CLIP image features and Sentence-Transformer
    text embeddings of the question content.

    Attributes:
        device: CUDA or CPU device for computation.
        text_model_name: Name of the Sentence-Transformer model.
        name_text_embeds: Cached text embeddings per image.
    """

    def __init__(
        self,
        device: Optional[str] = None,
        text_model_name: str = 'sentence-transformers/all-mpnet-base-v2'
    ):
        """
        Initialize the sample selector.

        Args:
            device: Computation device ('cuda' or 'cpu'). Auto-detected if None.
            text_model_name: Name of the Sentence-Transformer model for text embeddings.
        """
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = device

        self.sem_encoder = None
        self.preprocess = None
        self.text_model_name = text_model_name
        self.text_model = None
        self.name_text_embeds: Dict[str, torch.Tensor] = {}

    # ------------------------------------------------------------------
    # Model Loading
    # ------------------------------------------------------------------

    def _load_clip_model(self) -> clip.model.CLIP:
        """Load the CLIP model and cache the preprocessing transform."""
        if self.sem_encoder is None or self.preprocess is None:
            model, preprocess = clip.load("ViT-B/32", device=self.device, jit=False)
            model.eval()
            self.sem_encoder = model
            self.preprocess = preprocess
        return self.sem_encoder

    def _load_text_model(self) -> SentenceTransformer:
        """Load the Sentence-Transformer model."""
        if self.text_model is None:
            print(f"Loading text model: {self.text_model_name} (device={self.device})")
            self.text_model = SentenceTransformer(self.text_model_name, device=self.device)
        return self.text_model

    # ------------------------------------------------------------------
    # Image Features
    # ------------------------------------------------------------------

    def _image_to_tensor(self, image_path: str, size: Tuple[int, int] = (224, 224)) -> torch.Tensor:
        """
        Convert an image file to a preprocessed tensor.

        Args:
            image_path: Path to the image file.
            size: Target size for resizing.

        Returns:
            Preprocessed image tensor on the configured device.
        """
        if self.preprocess is None:
            self._load_clip_model()
        image = Image.open(image_path).convert("RGB")
        return self.preprocess(image).unsqueeze(0).to(self.device)

    def store_image_features(
        self,
        image_folder: str,
        feature_save_path: str,
        batch_size: int = 32
    ) -> Dict[str, torch.Tensor]:
        """
        Compute and cache CLIP image features for all images in a folder.

        Args:
            image_folder: Directory containing images.
            feature_save_path: Path to save/load cached features (pickle).
            batch_size: Batch size for CLIP encoding.

        Returns:
            Dict mapping image filename -> feature tensor (on device).
        """
        print("Computing image features...")

        # Try to load cached features
        if os.path.exists(feature_save_path):
            print(f"Loading cached features from: {feature_save_path}")
            with open(feature_save_path, 'rb') as f:
                name_feat_dict = pickle.load(f)

            # Move tensors to device
            for k, v in list(name_feat_dict.items()):
                if isinstance(v, torch.Tensor):
                    try:
                        name_feat_dict[k] = v.to(self.device)
                    except Exception:
                        name_feat_dict[k] = v.cpu().to(self.device)

            print(f"Loaded {len(name_feat_dict)} features")
            return name_feat_dict

        # Compute features
        sem_encoder = self._load_clip_model()
        valid_exts = (".jpg", ".jpeg", ".png")
        image_paths = [
            os.path.join(image_folder, f)
            for f in sorted(os.listdir(image_folder))
            if f.lower().endswith(valid_exts)
        ]

        name_feat_dict = {}

        with torch.no_grad():
            for i in tqdm(range(0, len(image_paths), batch_size), desc="CLIP features"):
                batch_paths = image_paths[i:i + batch_size]
                batch_tensors, batch_names = [], []

                for path in batch_paths:
                    try:
                        tensor = self._image_to_tensor(path)
                        batch_tensors.append(tensor)
                        batch_names.append(os.path.basename(path))
                    except Exception as e:
                        print(f"Failed to process: {path}, error: {e}")
                        continue

                if batch_tensors:
                    batch_tensor = torch.cat(batch_tensors, dim=0)
                    batch_features = sem_encoder.encode_image(batch_tensor)
                    batch_features = F.normalize(batch_features, p=2, dim=1)

                    for name, feat in zip(batch_names, batch_features):
                        name_feat_dict[name] = feat.detach()

        # Save to disk
        os.makedirs(os.path.dirname(feature_save_path) or ".", exist_ok=True)
        to_save = {
            k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
            for k, v in name_feat_dict.items()
        }
        with open(feature_save_path, 'wb') as f:
            pickle.dump(to_save, f, protocol=pickle.HIGHEST_PROTOCOL)

        # Move to device
        for k in list(name_feat_dict.keys()):
            try:
                name_feat_dict[k] = name_feat_dict[k].to(self.device)
            except Exception:
                name_feat_dict[k] = name_feat_dict[k].cpu().to(self.device)

        print(f"Computed {len(name_feat_dict)} features, saved to: {feature_save_path}")
        return name_feat_dict

    # ------------------------------------------------------------------
    # Question CSV Loading
    # ------------------------------------------------------------------

    def load_questions_map_from_csv(
        self,
        csv_path: str,
        image_folder: str,
        image_suffixes: Tuple[str, ...] = (".jpg", ".jpeg", ".png")
    ) -> Dict[str, str]:
        """
        Parse question CSV and build image_name -> question text mapping.

        Args:
            csv_path: Path to the CSV file with questions.
            image_folder: Folder containing images to match against.
            image_suffixes: Valid image file extensions.

        Returns:
            Dict mapping image filename -> question text.
        """
        print(f"Loading questions from: {csv_path}")

        # Increase CSV field size limit for large files
        max_int = sys.maxsize
        while True:
            try:
                csv.field_size_limit(max_int)
                break
            except OverflowError:
                max_int = int(max_int / 10)

        index2question: Dict[str, str] = {}

        def find_col_idx(header: List[str], candidates: List[str]) -> Optional[int]:
            """Find column index using flexible matching."""
            hlow = [h.strip().lower() for h in header]
            for cand in candidates:
                if cand in hlow:
                    return hlow.index(cand)
            for i, h in enumerate(hlow):
                for cand in candidates:
                    if cand in h:
                        return i
            return None

        # Try standard CSV parsing first
        try:
            with open(csv_path, 'r', encoding='utf-8-sig', errors='replace') as f:
                reader = csv.reader(f, delimiter=',')
                try:
                    header = next(reader)
                except StopIteration:
                    print("No readable rows in CSV")
                    return {}

                idx_col = find_col_idx(header, ['index', 'idx', 'id'])
                q_col = find_col_idx(header, ['question', 'question_text', 'q', 'prompt'])

                if idx_col is None or q_col is None:
                    # Fallback: first column = index, second = question
                    f.seek(0)
                    for row in reader:
                        if len(row) < 2:
                            continue
                        index2question[row[0].strip()] = row[1].strip()
                else:
                    for row in reader:
                        if not row or max(idx_col, q_col) >= len(row):
                            continue
                        idx = row[idx_col].strip()
                        q = row[q_col].strip()
                        if idx:
                            index2question[idx] = q

        except Exception as e:
            print(f"Falling back to pandas (reason: {e})")
            try:
                df = pd.read_csv(csv_path, sep=',', engine='python',
                                 encoding='utf-8-sig', dtype=str)
                cols = [c.strip().lower() for c in df.columns]

                idx_i = find_col_idx(df.columns, ['index', 'idx', 'id'])
                q_i = find_col_idx(df.columns, ['question', 'question_text', 'q', 'prompt'])

                idx_col_name = df.columns[idx_i] if idx_i is not None else df.columns[0]
                q_col_name = (df.columns[q_i] if q_i is not None
                              else (df.columns[1] if len(df.columns) > 1 else df.columns[0]))

                for _, row in df.iterrows():
                    idx = str(row[idx_col_name]).strip()
                    q = str(row[q_col_name]).strip()
                    if idx and q:
                        index2question[idx] = q

            except Exception as e2:
                print(f"Pandas parsing also failed: {e2}")
                raise e2

        # Match images to questions
        name_question_dict: Dict[str, str] = {}
        for fname in sorted(os.listdir(image_folder)):
            if not fname.lower().endswith(image_suffixes):
                continue
            base = os.path.splitext(fname)[0]
            base_key = base.split('_')[0]

            if base in index2question:
                name_question_dict[fname] = index2question[base]
            elif base_key in index2question:
                name_question_dict[fname] = index2question[base_key]

        print(f"Matched {len(name_question_dict)} images to questions")
        return name_question_dict

    # ------------------------------------------------------------------
    # Text Embeddings
    # ------------------------------------------------------------------

    def build_text_embeddings_for_images(
        self,
        name_question_dict: Dict[str, str]
    ) -> Dict[str, torch.Tensor]:
        """
        Encode question texts and cache embeddings per image.

        Args:
            name_question_dict: Mapping from image filename to question text.

        Returns:
            Dict mapping image filename -> normalized text embedding tensor.
        """
        if not name_question_dict:
            return {}

        text_model = self._load_text_model()
        image_names = list(name_question_dict.keys())
        questions = [
            name_question_dict[n] if name_question_dict[n] is not None else ""
            for n in image_names
        ]

        print("Encoding text embeddings...")
        embeddings = text_model.encode(
            questions,
            convert_to_tensor=True,
            device=self.device,
            normalize_embeddings=True
        )

        for nm, emb in zip(image_names, embeddings):
            if isinstance(emb, torch.Tensor):
                self.name_text_embeds[nm] = emb.detach()
            else:
                self.name_text_embeds[nm] = torch.tensor(emb, device=self.device)

        print(f"Cached {len(self.name_text_embeds)} text embeddings")
        return self.name_text_embeds

    # ------------------------------------------------------------------
    # Semantic Distance Calculation
    # ------------------------------------------------------------------

    def calculate_semantic_distance(
        self,
        image_name: str,
        sampled_features: torch.Tensor,
        name_feat_dict: Dict[str, torch.Tensor]
    ) -> float:
        """
        Compute average cosine similarity between an image and selected samples.

        Args:
            image_name: Name of the candidate image.
            sampled_features: Stacked features of already-selected samples.
            name_feat_dict: Dict of all image features.

        Returns:
            Average cosine similarity in [-1, 1].
        """
        if len(sampled_features) == 0:
            return 0.0
        if image_name not in name_feat_dict:
            return 0.0

        current_feat = name_feat_dict[image_name]
        avg_sampled_feat = sampled_features.mean(dim=0)

        return float(
            F.cosine_similarity(
                current_feat.squeeze(),
                avg_sampled_feat.squeeze(),
                dim=0
            ).item()
        )

    def calculate_text_semantic_distance(
        self,
        image_name: str,
        sampled_text_features: torch.Tensor,
        name_text_embeds: Dict[str, torch.Tensor]
    ) -> float:
        """
        Compute average cosine similarity between question embeddings.

        Args:
            image_name: Name of the candidate image.
            sampled_text_features: Stacked text embeddings of selected samples.
            name_text_embeds: Dict of all text embeddings.

        Returns:
            Average cosine similarity in [-1, 1].
        """
        if len(sampled_text_features) == 0:
            return 0.0
        if image_name not in name_text_embeds:
            return 0.0

        current_emb = name_text_embeds[image_name]
        avg_sampled_emb = sampled_text_features.mean(dim=0)

        return float(
            F.cosine_similarity(
                current_emb.squeeze(),
                avg_sampled_emb.squeeze(),
                dim=0
            ).item()
        )

    # ------------------------------------------------------------------
    # Greedy Sampling
    # ------------------------------------------------------------------

    def sample_discriminative_images_semantic(
        self,
        image_names: List[str],
        name_feat_dict: Dict[str, torch.Tensor],
        name_text_embeds: Dict[str, torch.Tensor],
        sample_num: int,
        sem_scale: float = 1.0,
        output_file: Optional[str] = None
    ) -> Dict[str, List]:
        """
        Greedily sample discriminative examples based on combined semantic similarity.

        Selection criterion: sampled_val = sem_scale * (1 - avg_sim)
        where avg_sim = (img_sim + text_sim) / 2

        Args:
            image_names: List of candidate image names.
            name_feat_dict: Dict of CLIP image features.
            name_text_embeds: Dict of text embeddings.
            sample_num: Number of samples to select.
            sem_scale: Scaling factor for similarity.
            output_file: Optional path to write sampling log.

        Returns:
            Dict with 'image_names' and 'indices' lists.
        """
        print(f"Starting semantic sampling of {sample_num} samples...")

        sampled_indices: List[int] = []
        sampled_image_features = torch.tensor([]).to(self.device)
        sampled_text_features = torch.tensor([]).to(self.device)
        sampled_set: set = set()

        fout = None
        if output_file:
            os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
            fout = open(output_file, 'w', encoding='utf-8')
            fout.write("# image_name img_sim text_sim avg_sim sampled_val\n")

        for i in tqdm(range(sample_num), desc="Sampling"):
            max_val, max_idx = -1e9, -1

            for j in range(len(image_names)):
                if j in sampled_set:
                    continue
                image_name = image_names[j]

                if image_name not in name_feat_dict:
                    continue
                if image_name not in name_text_embeds:
                    continue

                img_sim = self.calculate_semantic_distance(
                    image_name, sampled_image_features, name_feat_dict
                )
                text_sim = self.calculate_text_semantic_distance(
                    image_name, sampled_text_features, name_text_embeds
                )

                avg_sim = (img_sim + text_sim) / 2.0
                sampled_val = sem_scale * (1.0 - avg_sim)

                if sampled_val > max_val:
                    max_val, max_idx = sampled_val, j
                    best_img_sim = img_sim
                    best_text_sim = text_sim
                    best_avg_sim = avg_sim

            if max_idx == -1:
                print(f"No valid sample at iteration {i+1}, terminating")
                break

            sampled_indices.append(max_idx)
            sampled_set.add(max_idx)

            chosen_name = image_names[max_idx]
            current_feat = name_feat_dict[chosen_name]
            current_text = name_text_embeds[chosen_name]

            if len(sampled_image_features) == 0:
                sampled_image_features = current_feat.unsqueeze(0)
            else:
                sampled_image_features = torch.cat(
                    (sampled_image_features, current_feat.unsqueeze(0)), dim=0
                )

            if len(sampled_text_features) == 0:
                sampled_text_features = current_text.unsqueeze(0)
            else:
                sampled_text_features = torch.cat(
                    (sampled_text_features, current_text.unsqueeze(0)), dim=0
                )

            if fout:
                fout.write(
                    f"{chosen_name} {best_img_sim:.6f} {best_text_sim:.6f} "
                    f"{best_avg_sim:.6f} {max_val:.6f}\n"
                )

        if fout:
            fout.close()
            print(f"Sampling log saved to: {output_file}")

        print(f"Sampling complete: {len(sampled_indices)} samples selected")
        return {
            'image_names': [image_names[i] for i in sampled_indices],
            'indices': sampled_indices
        }


# ---------------------------------------------------------------------------
# CLI / Demo Entry Point
# ---------------------------------------------------------------------------

def main():
    """
    Demo/test for RefactoredSampleSelection.

    Note: Full execution requires:
    - Image folder with images
    - CSV file with question texts
    - CLIP and Sentence-Transformer models downloaded

    This main() provides a simple test that verifies the class can be
    instantiated and basic methods are callable.
    """
    import argparse

    parser = argparse.ArgumentParser(
        description="Test RefactoredSampleSelection class"
    )
    parser.add_argument(
        "--image_folder",
        type=str,
        default="data/images",
        help="Folder containing images"
    )
    parser.add_argument(
        "--question_csv",
        type=str,
        default="data/questions.csv",
        help="CSV with question texts"
    )
    parser.add_argument(
        "--feature_save_path",
        type=str,
        default="data/image_features.pkl",
        help="Path to save/load image features"
    )
    parser.add_argument(
        "--sample_num",
        type=int,
        default=100,
        help="Number of samples to select"
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device (cuda/cpu), auto-detected if None"
    )

    args = parser.parse_args()

    print("RefactoredSampleSelection Demo")
    print("=" * 50)
    print(f"Image folder: {args.image_folder}")
    print(f"Question CSV: {args.question_csv}")
    print(f"Feature path: {args.feature_save_path}")
    print(f"Sample num: {args.sample_num}")

    # Initialize selector
    device = args.device
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    selector = RefactoredSampleSelection(device=device)
    print(f"Device: {selector.device}")

    # Check if files exist for full run
    if os.path.exists(args.image_folder) and os.path.exists(args.question_csv):
        print("\nRunning full sampling pipeline...")

        # Store image features
        name_feat_dict = selector.store_image_features(
            image_folder=args.image_folder,
            feature_save_path=args.feature_save_path,
            batch_size=32
        )

        # Build question mapping
        name_question_dict = selector.load_questions_map_from_csv(
            csv_path=args.question_csv,
            image_folder=args.image_folder
        )

        # Build text embeddings
        name_text_embeds = selector.build_text_embeddings_for_images(
            name_question_dict=name_question_dict
        )

        # Get valid image names
        image_names = sorted([
            nm for nm in name_feat_dict.keys()
            if nm in name_text_embeds
        ])
        print(f"Valid images with both features and text: {len(image_names)}")

        if len(image_names) > 0:
            # Sample
            sample_num = min(args.sample_num, len(image_names))
            result = selector.sample_discriminative_images_semantic(
                image_names=image_names,
                name_feat_dict=name_feat_dict,
                name_text_embeds=name_text_embeds,
                sample_num=sample_num,
                sem_scale=1.0,
                output_file=None
            )
            print(f"\nSelected {len(result['indices'])} samples")
    else:
        print("\nDemo mode: files not found, skipping full run")
        print("Class initialization successful.")


if __name__ == "__main__":
    main()
