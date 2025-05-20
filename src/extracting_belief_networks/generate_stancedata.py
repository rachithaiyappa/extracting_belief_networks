# @Author: Rachith Aiyappa
# @Date: 2025-05-15

import pandas as pd
import pickle as pkl
from openai import OpenAI
from extracting_belief_networks.utils.api_key_manager import APIKeyManager
from extracting_belief_networks.utils.args import get_stance_args
from typing import List, Optional, Any, Union
from extracting_belief_networks.utils.logger import CustomLogger
from pathlib import Path


class StanceDataGenerator:
    def __init__(self) -> None:
        self.logger = CustomLogger(__name__).get_logger()
        self.df: Optional[pd.DataFrame] = None
        self.prompt: Optional[str] = None
        self.client: Optional[OpenAI] = None

    def load_data(self, population_tweets: Union[Path, str], user_id: str) -> None:
        self.logger.info(f"Loading tweets from {population_tweets} for user {user_id}")
        try:
            self.df = pd.read_csv(population_tweets, dtype=str)
            self.df = self.df[self.df.user_id == user_id]
            self.logger.info(f"Loaded {len(self.df)} tweets for user {user_id}")
        except Exception as e:
            self.logger.error(f"Failed to load data: {e}")
            raise

    def extract_keywords(
        self, concept: str, keywords_file: Union[Path, str]
    ) -> List[str]:
        self.logger.info(
            f"Extracting keywords for concept '{concept}' from {keywords_file}"
        )
        try:
            keywords = pd.read_csv(keywords_file, delimiter=",", dtype=str)
            keyword_list = keywords[keywords["concept"] == concept][
                "keywords"
            ].to_list()
            if keyword_list and ":" in keyword_list[0]:
                return keyword_list[0].split(":")
            return keyword_list
        except Exception as e:
            self.logger.error(f"Failed to extract keywords: {e}")
            raise

    def filter_tweets(
        self, x: pd.Series, keyword_a: List[str], keyword_b: List[str]
    ) -> str:
        return "".join(
            f"Tweet{i+1}: {tweet}\n"
            for i, tweet in enumerate(x)
            if any(k in tweet.lower() for k in keyword_a)
            and any(k in tweet.lower() for k in keyword_b)
        )

    def make_document(self, belief_edge: str, keywords_file: Union[Path, str]) -> None:
        self.logger.info(f"Making document for belief edge '{belief_edge}'")
        if "---" in belief_edge:
            concept_a, concept_b = belief_edge.split("---")
            keyword_a = self.extract_keywords(concept_a, keywords_file)
            keyword_b = self.extract_keywords(concept_b, keywords_file)
            self.df = (
                self.df.groupby("user_id")["text"]
                .apply(lambda x: self.filter_tweets(x, keyword_a, keyword_b))
                .reset_index()
            )
        else:
            self.df = (
                self.df.groupby("user_id")["text"]
                .apply(
                    lambda x: "".join(
                        f"Tweet{i+1}: {tweet}\n" for i, tweet in enumerate(x)
                    )
                )
                .reset_index()
            )
        self.logger.info("Document creation complete.")

    def load_prompt(self, prompt_file: Union[Path, str], belief_edge: str) -> None:
        self.logger.info(
            f"Loading prompt for belief edge '{belief_edge}' from {prompt_file}"
        )
        try:
            prompts = pd.read_csv(prompt_file, delimiter=":", dtype=str)
            self.prompt = prompts[prompts.entity_name == belief_edge].prompt.values[0]
        except Exception as e:
            self.logger.error(f"Failed to load prompt: {e}")
            raise

    def save_response(
        self, output_file: str, response: Any, nostance: bool = False
    ) -> None:
        try:
            with open(output_file, "wb") as f:
                if nostance:
                    self.logger.info(f"Writing NOSTANCE response to {output_file}")
                else:
                    self.logger.info(f"Writing response to {output_file}")
                pkl.dump(response, f)
        except Exception as e:
            self.logger.error(f"Failed to save response: {e}")
            raise

    def generate_stance(self, api_key: str, output_file: str) -> None:
        self.logger.info("Generating stance using OpenAI API")
        self.client = OpenAI(api_key=api_key)
        if len(self.df.iloc[0]["text"]) == 0:
            self.save_response(output_file, "No-Stance", nostance=True)
            self.logger.warning("No stance found, exiting.")
            return
        try:
            responses = self.client.chat.completions.create(
                model="gpt-4-0125-preview",
                messages=[
                    {"role": "system", "content": f"{self.prompt}"},
                    {"role": "user", "content": f"{self.df.iloc[0]['text']}"},
                ],
                temperature=0,
                seed=0,
                response_format={"type": "json_object"},
            )
            response = responses.choices[0].message.content
            self.save_response(output_file, response)
            self.logger.info("Stance generation complete.")
        except Exception as e:
            self.logger.error(f"Failed to generate stance: {e}")
            raise

    def run(
        self,
        population_tweets: Union[Path, str],
        user_id: str,
        belief_edge: str,
        prompt_file: Union[Path, str],
        keywords_file: Union[Path, str],
        api_key: str,
        output_stance_file: Union[Path, str],
    ) -> None:
        self.load_data(population_tweets, user_id)
        self.make_document(belief_edge, keywords_file)
        self.load_prompt(prompt_file, belief_edge)
        self.generate_stance(api_key, output_stance_file)


if __name__ == "__main__":
    api_key = APIKeyManager.get_api_key()
    args = get_stance_args().parse_args()
    population_tweets = args.tweets
    user_id = args.user_id
    belief_edge = args.belief
    prompt_file = args.prompt_file
    keywords_file = args.keyword_file
    output_stance_file = args.output_stance_file

    generator = StanceDataGenerator()
    generator.run(
        population_tweets,
        user_id,
        belief_edge,
        prompt_file,
        keywords_file,
        api_key,
        output_stance_file,
    )
