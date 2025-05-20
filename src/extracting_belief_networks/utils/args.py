# @Author: Rachith Aiyappa
# @Date: 2025-05-15

import argparse

def get_stance_args():
    parser = argparse.ArgumentParser(description="Arguments to get stance")
    parser.add_argument(
        "--tweets",
        type=str,
        required=True,
        help="Path to the csv file containing tweets",
    )
    parser.add_argument(
        "--user_id",
        type=str,
        required=True,
        help="user id to create the document for",
    )

    parser.add_argument(
        "--belief",
        type=str,
        required=True,
        help="the edge for which we need to infer beliefs.",
    )

    parser.add_argument(
        "--prompt_file",
        type=str,
        required=True,
        help="Path to CSV containing prompt for a given belief",
    )
    parser.add_argument(
        "--keyword_file", type=str, required=True, help="keywords used to filter tweets"
    )
    parser.add_argument(
        "--output_stance_file",
        type=str,
        help="Path to store stance",
    )
    return parser


def get_graph_args():
    import argparse

    parser = argparse.ArgumentParser(
        description="Arguments for generating graphs from stance data"
    )
    parser.add_argument(
        "--user_data",
        type=str,
        required=True,
        help="Directory containing user stance pickle files",
    )
    parser.add_argument(
        "--beliefs_to_consider",
        type=str,
        required=True,
        help="Colon-separated list of beliefs to consider",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        required=True,
        help="CSV file to write the output graph data",
    )
    return parser


def get_draw_graph_args():
    parser = argparse.ArgumentParser(
        description="Draw a belief network graph from CSV files"
    )
    parser.add_argument(
        "--network_file", type=str, required=True, help="CSV file with network edges"
    )
    parser.add_argument(
        "--node_labels_file",
        type=str,
        required=True,
        help="CSV file mapping node ids to labels",
    )
    parser.add_argument(
        "--output_file", type=str, required=True, help="Path to save the output image"
    )
    return parser


def get_community_graph_args():
    import argparse

    parser = argparse.ArgumentParser(description="Draw and analyze community graphs")
    parser.add_argument(
        "--network_dir",
        type=str,
        required=True,
        help="Directory with user network CSVs",
    )
    parser.add_argument(
        "--affiliations_file",
        type=str,
        required=True,
        help="CSV with user affiliations",
    )
    parser.add_argument(
        "--node_labels_file",
        type=str,
        required=True,
        help="CSV mapping node ids to labels",
    )
    parser.add_argument(
        "--users", type=str, required=True, help="Colon-separated user ids"
    )
    parser.add_argument(
        "--triad_coherence_output_file",
        type=str,
        required=True,
        help="Triad coherence output file",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        required=True,
        help="Output file for community graph",
    )
    parser.add_argument(
        "--party",
        type=str,
        choices=["dem", "rep"],
        required=True,
        help="'dem' for Democrat or 'rep' for Republican.",
    )

    return parser


def get_belief_prediction_args():
    parser = argparse.ArgumentParser(description="Belief prediction analysis")
    parser.add_argument(
        "--network_dir",
        type=str,
        required=True,
        help="Directory with user network CSVs",
    )
    parser.add_argument(
        "--affiliations_file",
        type=str,
        required=True,
        help="CSV with user affiliations",
    )
    parser.add_argument(
        "--node_labels_file",
        type=str,
        required=True,
        help="CSV mapping node ids to labels",
    )
    parser.add_argument(
        "--users", type=str, required=True, help="Colon-separated user ids"
    )
    parser.add_argument(
        "--output_file",
        type=str,
        required=True,
        help="Output file",
    )
    parser.add_argument("--output_file_complex", required=True)
    parser.add_argument(
        "--edges_output_file",
        type=str,
        required=True,
        help="Output file to store edges.",
    )
    parser.add_argument(
        "--triads_output_file",
        type=str,
        required=True,
        help="Output file to store triads.",
    )
    return parser


def get_plot_edges_triads_args():
    parser = argparse.ArgumentParser(
        description="Plot edge and triad statistics for belief networks."
    )
    parser.add_argument(
        "--pop_edges_file",
        required=True,
        help="Path to pickle file with edge information.",
    )
    parser.add_argument(
        "--pop_triads_file",
        required=True,
        help="Path to pickle file with triad information.",
    )
    parser.add_argument(
        "--users", type=str, required=True, help="Colon-separated user ids"
    )
    parser.add_argument(
        "--output_edges_plot",
        required=True,
        help="Path to store the plot of the edges.",
    )
    parser.add_argument(
        "--output_triads_plot",
        required=True,
        help="Path to store the plot of the triads.",
    )
    parser.add_argument(
        "--party",
        type=str,
        choices=["dem", "rep", "all"],
        required=True,
        help="'dem' for Democrat or 'rep' for Republican. 'all' for both groups.",
    )
    return parser


def get_plot_shared_edges_triads_args():
    parser = argparse.ArgumentParser(
        description="Plot edge and triad statistics for belief networks."
    )
    parser.add_argument(
        "--pop_edges_file",
        required=True,
        help="Path to pickle file with edge information.",
    )
    parser.add_argument(
        "--pop_triads_file",
        required=True,
        help="Path to pickle file with triad information.",
    )
    parser.add_argument(
        "--users", type=str, required=True, help="Colon-separated user ids"
    )
    parser.add_argument(
        "--output_shared_edges_plot",
        required=True,
        help="Path to store the plot of the shared edges.",
    )
    parser.add_argument(
        "--output_shared_triads_plot",
        required=True,
        help="Path to store the plot of the shared triads.",
    )
    return parser


def get_core_belief_args():
    parser = argparse.ArgumentParser(
        description="Analyze and plot core beliefs in belief networks."
    )
    parser.add_argument(
        "--network_dir",
        type=str,
        required=True,
        help="Directory with user network CSVs",
    )
    parser.add_argument(
        "--affiliations_file",
        type=str,
        required=True,
        help="CSV with user affiliations",
    )
    parser.add_argument(
        "--node_labels_file",
        type=str,
        required=True,
        help="CSV mapping node ids to labels",
    )
    parser.add_argument(
        "--users", type=str, required=True, help="Colon-separated user ids"
    )
    parser.add_argument(
        "--output_file",
        type=str,
        required=True,
        help="Output file",
    )
    parser.add_argument(
        "--party",
        type=str,
        choices=["dem", "rep"],
        required=True,
        help="'dem' for Democrat or 'rep' for Republican.",
    )
    parser.add_argument("--top", type=int, default=10)
    return parser


def get_candidate_coherence_args():
    parser = argparse.ArgumentParser(
        description="Analyze and plot candidate coherence in belief networks."
    )
    parser.add_argument(
        "--network_dir",
        type=str,
        required=True,
        help="Directory with user network CSVs",
    )
    parser.add_argument(
        "--affiliations_file",
        type=str,
        required=True,
        help="CSV with user affiliations",
    )
    parser.add_argument(
        "--node_labels_file",
        type=str,
        required=True,
        help="CSV mapping node ids to labels",
    )
    parser.add_argument(
        "--users", type=str, required=True, help="Colon-separated user ids"
    )
    parser.add_argument(
        "--output_file",
        type=str,
        required=True,
        help="Output file",
    )
    return parser
