# @Author: Rachith Aiyappa
# @Date: 2025-05-15

import pytest
import pandas as pd
from unittest.mock import patch, MagicMock
from extracting_belief_networks.generate_stancedata import StanceDataGenerator


@pytest.fixture
def sample_tweets(tmp_path):
    df = pd.DataFrame(
        {
            "user_id": ["user1", "user1", "user2", "user1"],
            "text": [
                "Climate change is real",
                "I love solar power",
                "Not related",
                "solar power mitigates climate change",
            ],
        }
    )
    file = tmp_path / "tweets.csv"
    df.to_csv(file, index=False)
    return str(file)


@pytest.fixture
def sample_keywords(tmp_path):
    df = pd.DataFrame(
        {"concept": ["climate", "solar"], "keywords": ["climate:change", "solar:power"]}
    )
    file = tmp_path / "keywords.csv"
    df.to_csv(file, index=False)
    return str(file)


@pytest.fixture
def sample_prompts(tmp_path):
    import csv

    file = tmp_path / "prompts.csv"
    with open(file, "w", newline="") as f:
        writer = csv.writer(f, delimiter=":")
        writer.writerow(["entity_name", "prompt"])
        writer.writerow(["climate---solar", "What is the stance?"])
    return str(file)


def test_load_data(sample_tweets):
    gen = StanceDataGenerator()
    gen.load_data(sample_tweets, "user1")
    assert len(gen.df) == 3
    assert all(gen.df.user_id == "user1")


def test_extract_keywords(sample_keywords):
    gen = StanceDataGenerator()
    keywords = gen.extract_keywords("climate", sample_keywords)
    assert "climate" in keywords or "change" in keywords


def test_make_document(sample_tweets, sample_keywords):
    gen = StanceDataGenerator()
    gen.load_data(sample_tweets, "user1")
    gen.make_document("climate---solar", sample_keywords)
    assert "climate" in gen.df.iloc[0]["text"]
    assert "solar" in gen.df.iloc[0]["text"]


def test_load_prompt(sample_prompts):
    gen = StanceDataGenerator()
    gen.load_prompt(sample_prompts, "climate---solar")
    assert "stance" in gen.prompt


@patch("extracting_belief_networks.generate_stancedata.OpenAI")
def test_generate_stance(
    mock_openai, tmp_path, sample_tweets, sample_keywords, sample_prompts
):
    # Mock OpenAI response
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.choices = [MagicMock(message=MagicMock(content='{"stance": "pro"}'))]
    mock_client.chat.completions.create.return_value = mock_response
    mock_openai.return_value = mock_client

    output_file = tmp_path / "output.pkl"
    gen = StanceDataGenerator()
    gen.load_data(sample_tweets, "user1")
    gen.make_document("climate---solar", sample_keywords)
    gen.load_prompt(sample_prompts, "climate---solar")
    gen.generate_stance("fake-key", str(output_file))

    import pickle

    with open(output_file, "rb") as f:
        result = pickle.load(f)
    assert "pro" in result
