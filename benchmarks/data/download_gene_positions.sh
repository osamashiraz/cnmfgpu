#!/bin/bash
# Mouse gene positions (GRCm39) from Ensembl BioMart: gene, chromosome, start, end, ensembl id. Used by dilly_cnv_check.py.
cd "$(dirname "$0")"
(printf 'gene\tchromosome\tstart\tend\tensembl\n'
 curl -sL -G "https://www.ensembl.org/biomart/martservice" --data-urlencode 'query=<?xml version="1.0" encoding="UTF-8"?><!DOCTYPE Query><Query virtualSchemaName="default" formatter="TSV" header="0" uniqueRows="1"><Dataset name="mmusculus_gene_ensembl" interface="default"><Attribute name="external_gene_name"/><Attribute name="chromosome_name"/><Attribute name="start_position"/><Attribute name="end_position"/><Attribute name="ensembl_gene_id"/></Dataset></Query>') > mouse_gene_positions.tsv
wc -l mouse_gene_positions.tsv
