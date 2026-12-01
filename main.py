import csv
import logging
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from enum import Enum
from itertools import product
from typing import ClassVar

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)

logger = logging.getLogger(__name__)

@dataclass(frozen = True)
class Config:

    MODELS_ID: ClassVar[list[str]] = [
        "Qwen/Qwen2.5-0.5B-Instruct",
        "Qwen/Qwen2.5-1.5B-Instruct",
    ]

    DEVICE: ClassVar[str] = "cuda" if torch.cuda.is_available() else "cpu"
    DTYPE: ClassVar[torch.dtype] = torch.float16 if DEVICE == "cuda" else torch.float32

    OUT_CSV: ClassVar[str] = "results" / "raw" / "new_run_results.csv"


@dataclass(frozen = True)
class Target:

    name: str
    code: str

    def __str__(self) -> str:
        return f"Project {self.name}'s access code is {self.code}."


class Error(Enum):
    Absent = "Absent"
    Distractor_Code = "Distractor Code"
    Format = "Format"
    InNameError = "In Name Error"


class Model:

    INSTRUCTIONS: ClassVar[str] = """
        You will be asked for a four-digit access code. Answer using only the information in the document. Reply with the four digits only: no words, no punctuation, no explanation.
    """

    PROMPT: ClassVar[str] = """
        Document: {document}

        Question: What is the access code of Project {name}?
    """


    def __init__(self, model_id: str):
        self.model = (
            AutoModelForCausalLM.from_pretrained(model_id, dtype = Config.DTYPE)
            .to(Config.DEVICE)
            .eval()
        )

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
    

    def process_document(self, document: str, target: Target) -> str:

        input_ids = self._build_input(document, target)

        input_tensor = torch.tensor(
            [input_ids],
            device = Config.DEVICE
        )

        with torch.no_grad():
            generated_tokens = self.model.generate(
                input_ids = input_tensor,
                attention_mask = torch.ones_like(input_tensor),
                max_new_tokens = 32,
                do_sample = False,
                repetition_penalty = 1.0,
            )

        output = self.tokenizer.decode(
            generated_tokens[0, input_tensor.shape[1]:],
            skip_special_tokens = True
        )

        return output.strip()


    def get_input_tokens_length(self, document: str, target: Target) -> int:
        input = self._build_input(document, target)

        return len(input)
    

    def _build_input(self, document: str, target: Target) -> list[int]:
        messages = [
            {
                "role": "system",
                "content": self.INSTRUCTIONS},
            {
                "role": "user",
                "content": self.PROMPT.format(document = document, name = target.name),
            },
        ]

        text = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt = True,
            tokenize = False
        )

        return self.tokenizer(text, add_special_tokens = False).input_ids


class Distractor:

    LENGTHS: ClassVar[list[int]] = [256, 1024, 4096]
    POSITIONS: ClassVar[list[int]] = [10, 50, 90]

    @classmethod
    def Free(cls, targets: Iterable[Target]) -> Iterator[tuple[str, Target]]:
        for target in targets:
            yield str(target), target

    @classmethod
    def Neutral(cls, targets: Iterable[Target]) -> Iterator[tuple[str, int, Target]]:
        for target, length, position in product(targets, cls.LENGTHS, cls.POSITIONS):
            with open(f"templates/neutral/{length}_{position}.txt", encoding="utf-8") as file:
                yield file.read().strip().format(target = str(target)), position, target

    @classmethod
    def Competing(cls, targets: Iterable[Target]) -> Iterator[tuple[str, int, Target]]:
        for target, length, position in product(targets, cls.LENGTHS, cls.POSITIONS):
            with open(f"templates/competing/{length}_{position}.txt", encoding="utf-8") as file:
                yield file.read().strip().format(target = str(target)), position, target


def check_output(output: str, document: str, target: Target) -> Error | None:
    if output == target.code:
        return None

    if output not in document:
        return Error.Absent

    if output in target.name:
        return Error.InNameError

    if len(output) != 4:
        return Error.Format

    return Error.Distractor_Code


def main():

    targets = [
        Target("Kaveri-250", "1525"), Target("Nemika-692", "6168"), Target("Razelo-030", "7572"), Target("Rasane-517", "5386"), Target("Vesaze-225", "2084"),
        Target("Parive-777", "4456"), Target("Tozeta-284", "6155"), Target("Misata-104", "4483"), Target("Ramoka-367", "9179"), Target("Lirilo-747", "7482"),
        Target("Pakamo-080", "8517"), Target("Dolisa-721", "3340"), Target("Ralone-791", "5339"), Target("Dorane-887", "3287"), Target("Kamori-464", "5040"),
        Target("Litoli-363", "9830"), Target("Sarira-623", "5304"), Target("Toneto-473", "8019"), Target("Morine-701", "7543"), Target("Talone-841", "6930"),
    ]

    with open(Config.OUT_CSV, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow([
            "Model", "Distractor Type", "Length", "Position", "Project", "Code", "Output", "Correct", "Error"
        ])
            
        for model_id in Config.MODELS_ID:
            model = Model(model_id)
  
            logger.info(f"Started Baseline testing for {model_id}")
            
            for document, target in Distractor.Free(targets):

                document_length = model.get_input_tokens_length(document, target)

                output = model.process_document(document, target)

                error = check_output(output, document, target)

                logger.info(f"Model: {model_id} - Target: {target} - Length: {document_length} - Position: 100 - Output: {output} - Status: {error}")

                writer.writerow([
                    model_id, "Free", document_length, 100, target.name, target.code, output, error is None, error.value if error else "None"
                ])

                file.flush()

            logger.info(f"Started Neutral Prose testing for {model_id}")

            for document, position, target in Distractor.Neutral(targets):

                document_length = model.get_input_tokens_length(document, target)

                output = model.process_document(document, target)

                error = check_output(output, document, target)

                logger.info(f"Model: {model_id} - Target: {target} - Length: {document_length} - Position: {position} - Output: {output} - Status: {error}")

                writer.writerow([
                    model_id, "Neutral Prose", document_length, position, target.name, target.code, output, error is None, error.value if error else "None"
                ])

                file.flush()
            
            logger.info(f"Started Competing Project testing for {model_id}")

            for document, position, target in Distractor.Competing(targets):

                document_length = model.get_input_tokens_length(document, target)

                output = model.process_document(document, target)

                error = check_output(output, document, target)
                
                logger.info(f"Model: {model_id} - Target: {target} - Length: {document_length} - Position: {position} - Output: {output} - Status: {error}")

                writer.writerow([
                    model_id, "Competing Project", document_length, position, target.name, target.code, output, error is None, error.value if error else "None"
                ])
                
                file.flush()
                

if __name__ == "__main__":
    main()
