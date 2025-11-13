
import pandas as pd
import networkx as nx
import os 
import polars as pl

import pandas as pd
import networkx as nx


def get_trade_network(hs_code_list: list, trade_data_df: pd.DataFrame, hs_col_name = "product", weight_col_name = "value"):
    '''Get the trade network for a list of HS Codes. HS Codes need to be either 4-digit (heading) or 6-digit (subheading). 
    When providing a heading, all related 6-digit subheadings are selected'''
    final_trade_data = pd.DataFrame()

    # filter for trade data
    for hs_code in hs_code_list:
        trade_data_filtered = {}

        # if hs code is a 4-digit heading instead of a 6-digit subheading -> select full range
        if hs_code < 10000: 
            trade_data_filtered = trade_data_df[(trade_data_df[hs_col_name] >= hs_code * 100) & (trade_data_df[hs_col_name] < (hs_code + 1) * 100)]
        elif hs_code >= 100000:
            trade_data_filtered = trade_data_df[trade_data_df[hs_col_name] == hs_code]
        else:
            raise ValueError("Did you supply a 5 digit HS Code? HS Code: " + str(hs_code))
        
        final_trade_data = pd.concat([final_trade_data, trade_data_filtered])

    # summarize for each country
    final_trade_data = final_trade_data.groupby(["exporter", "importer"], as_index=False)[weight_col_name].sum()

    # rename 'value'/'quantity' column to 'weight'; filter unneccassary columns
    final_trade_data["weight"] = final_trade_data[weight_col_name]
    final_trade_data = final_trade_data[["exporter", "importer", "weight"]]

    # create graph
    trade_graph = nx.from_pandas_edgelist(df=final_trade_data, source="exporter", target="importer", edge_attr="weight", create_using=nx.DiGraph)
    
    return trade_graph

def export_graph(graph: nx.DiGraph, graph_name: str):
    '''Export a networkx graph to gexf format in the export folder. 
    Add weighted degree attributes to nodes.'''

    # add weighted degrees - gephi is not capable of computing that by itself
    out_degree_df = {k:v for k,v in graph.out_degree(weight="weight")}
    in_degree_df = {k:v for k,v in graph.in_degree(weight="weight")}
    total_degree_df = {k:v for k,v in graph.degree(weight="weight")}

    nx.set_node_attributes(graph, out_degree_df, "weighted_out_degree")
    nx.set_node_attributes(graph, in_degree_df, "weighted_in_degree")
    nx.set_node_attributes(graph, total_degree_df, "weighted_degree")

    nx.write_gexf(G = graph, path="./exported_data/" + graph_name + ".gexf")


def get_in_out_degree_df(digraph: nx.DiGraph):
    '''Get the in and the out degree of a digraph as a dataframe'''
    result_df = pd.DataFrame()
    
    out_degree_df = pd.DataFrame(digraph.out_degree(weight="weight")).rename(columns={0: "node", 1: "out_degree"})
    in_degree_df = pd.DataFrame(digraph.in_degree(weight="weight")).rename(columns={0: "node", 1: "in_degree"})

    result_df = pd.merge(out_degree_df, in_degree_df, how="outer", on="node")

    return result_df

def get_two_graphs_in_out_degree_df(digraph_2017: nx.DiGraph, digraph_2023: nx.DiGraph):
    degrees_2017 = get_in_out_degree_df(digraph_2017).rename(columns={"out_degree": "out_degree_2017", "in_degree": "in_degree_2017"})
    degrees_2023 = get_in_out_degree_df(digraph_2023).rename(columns={"out_degree": "out_degree_2023", "in_degree": "in_degree_2023"})
    return pd.merge(degrees_2017, degrees_2023, how="outer", on="node")

def load_patent_data(cpc_codes_list: list = ["H01L"]):
    
    '''Loads serialized arrow file if one exists. 
    If no arrow file exists, raw data is loaded and neccessary transformations are applied. 
    Finally, data is written into an arrow file. 
    If you want to create a fresh arrow file, just delete the existing one in ./interim_data/'''

    oecd_citations_final = pl.DataFrame()

    if(os.path.isfile("./interim_data/oecd_citations_final.arrow")):
        # if cache file exists, read and return
        oecd_citations_final = pl.read_ipc("./interim_data/oecd_citations_final.arrow")
    else:
        oecd_citations_final = build_citations_df(cpc_codes_list)
        oecd_citations_final.write_ipc("./interim_data/oecd_citations_final.arrow")

    return oecd_citations_final

def build_citations_df(cpc_codes_list: list):
    '''Efficiently loads data from disk into memory while filtering and merging relevant datasets'''
    # define dirs 
    oecd_tpf_dir = "./original_data/OECD_TPF_202502/"
    oecd_han_dir = "./original_data/oecd_han/"

    # load raw TPF and HAN data
    tpf_cpc = pl.read_csv(oecd_tpf_dir + "202501_TPF_CPC.txt", separator="|")
    tpf_applicants = pl.read_csv(oecd_tpf_dir + "202501_TPF_Applicants.txt", separator="|")
    han_patents = pl.read_csv(oecd_han_dir + "202502_HAN_PATENTS.txt", separator="|")
    han_names = pl.read_csv(oecd_han_dir + "202502_HAN_NAMES.txt", separator="|")

    # list of selected family_ids
    tpf_cpc_filtered_family_ids = tpf_cpc.filter(
            (pl.col("CPC").str.contains_any(cpc_codes_list)) &
            (pl.col("Family_id") >= 1554926)                
        ).select(pl.col("Family_id")).get_column("Family_id").unique().to_list()

    # list of all appln_ids associated with the selected family_ids 
    tpf_cpc_filtered_appln_ids = tpf_cpc.filter(
            pl.col("Family_id").is_in(tpf_cpc_filtered_family_ids)
        ).get_column("Appln_id").unique().to_list()

    ### load citations for selected patents from oecd citations database
    ### raw data is too large to load everything into the memory. therefore i use lazyframes. 
    
    # columns to select from each dataframe
    col_list = ["citing_appln_id", "cited_appln_id", "cited_pub_date", "cit_total", "citn_origin", "citn_category"]

    oecd_citations_base_dir = "./original_data/oecd_citations/"
    oecd_citations_files = ["202501_EPO_CITATIONS.txt", "202501_PCT_CITATIONS.txt", "202501_USPTO_CITATIONS_1.txt", 
                            "202501_USPTO_CITATIONS_2.txt", "202501_USPTO_CITATIONS_3.txt", "202501_USPTO_CITATIONS_5.txt", 
                            "202501_USPTO_CITATIONS_5.txt"]
    
    # iterate over list of files. lazyframe.collect() writes data to memory 
    oecd_citations_lazyframes = []
    for file in oecd_citations_files:
        citations_file = pl.scan_csv(source=oecd_citations_base_dir + file, separator="|")
        db_origin = "US" if file.__contains__("USPTO") else "EPO" if file.__contains__("EPO") else "PCT" 
        citations_file = citations_file.rename({str(col):str(col).lower() for col in citations_file.collect_schema().names()}
                                            ).select(
                                                pl.selectors.by_name(col_list)
                                            ).filter(
                                                pl.col("citing_appln_id").is_in(tpf_cpc_filtered_appln_ids)
                                            ).with_columns(pl.lit(db_origin).alias("db_origin"))
        oecd_citations_lazyframes.append(citations_file)

    oecd_citations = pl.concat(oecd_citations_lazyframes).collect()

    # add country codes for citing and cited patent
    # cited patents
    oecd_cited_applnids = oecd_citations["cited_appln_id"].implode()

    # merge han_patents and han_names -> contains some duplicate appln_ids -> some patents have been collaboratively introduced from different countries 
    han_merged_cited = han_patents.filter(
                                        pl.col("Appln_id").is_in(oecd_cited_applnids)
                                    ).select(
                                        "HAN_ID", "Appln_id"
                                    ).join(
                                        other=han_names,
                                        how="left",
                                        on="HAN_ID"
                                    ).unique(subset=["Appln_id", "Person_ctry_code"]
                                    ).select(
                                        "Appln_id", "Person_ctry_code"
                                    ).rename({"Appln_id": "cited_appln_id", "Person_ctry_code": "cited_country"})

    oecd_citations_merge1 = oecd_citations.join(
                                            other=han_merged_cited,
                                            how="left",
                                            on="cited_appln_id"
                                        )

    # add country codes for citing patents

    oecd_citing_applnids = oecd_citations["citing_appln_id"].implode()


    han_merged_citing = han_patents.filter(
                                        pl.col("Appln_id").is_in(oecd_citing_applnids)
                                    ).select(
                                        "HAN_ID", "Appln_id"
                                    ).join(
                                        other=han_names,
                                        how="left",
                                        on="HAN_ID"
                                    ).unique(subset=["Appln_id", "Person_ctry_code"]
                                    ).select(
                                        "Appln_id", "Person_ctry_code"
                                    ).rename({"Appln_id": "citing_appln_id", "Person_ctry_code": "citing_country"})

    oecd_citations_merge2 = oecd_citations_merge1.join(
                                            other=han_merged_citing,
                                            how="left",
                                            on="citing_appln_id"
                                        )

    # drop entries without cited patent appln id, or without citing / cited country
    oecd_citations_final = oecd_citations_merge2.drop_nulls(
                                                    subset=["cited_appln_id","cited_country", "citing_country"]
                                                ).drop_nans(
                                                    # only works with numeric values
                                                    subset=["cited_appln_id"]
                                                )

    oecd_citations_final = oecd_citations_final.unique(subset=["cited_appln_id", "citing_appln_id", "cited_country", "citing_country"])

    # merges / joins above duplicate citation entries, since some citing and cited patents have been introduced 
    # collaboratively by applicants from differents countries. To adress this, a weight column is added. 
    #
    # add weight column: 1 for all patent citations with exactly one origin / one destination country, 
    # for all others: weight=1/n where n = number of countries
    oecd_citations_final = oecd_citations_final.with_columns([
        pl.len().over(["cited_appln_id", "citing_appln_id"]).alias("n"),
    ]).with_columns([
        (1 / pl.col("n")).alias("weight")
    ]).drop("n")

    return oecd_citations_final