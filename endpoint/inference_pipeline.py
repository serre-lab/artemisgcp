import kfp
from kfp.v2 import compiler
from google.cloud import aiplatform
import kfp.components as comp
import os

project_id = 'acbm-317517'
region = 'US-CENTRAL1'
pipeline_root_path = 'gs://vertex-ai-sdk-pipelines'

def preprocess(video_file: str) -> list:
    import dask.dataframe as dd
    from get_embedding_nopad import run_i3d
    from urllib.parse import urlparse

    def download_blob(bucket_name, source_blob_name, destination_file_name):
        from google.cloud import storage
        storage_client = storage.Client()
        bucket = storage_client.bucket(bucket_name)
        blob = bucket.blob(source_blob_name)
        blob.download_to_filename(destination_file_name)

    print(
        "Blob {} downloaded to {}.".format(
            source_blob_name, destination_file_name
        )
    )

    def parse_url(url: str):
        o = urlparse(url)
        return o.netloc, o.path

    model_folder_name = "models"

    pickle_files = []

    for videos in video_file:
        bucket_name, source_blob_name = parse_url(videos)
        download_blob(bucket_name, source_blob_name, 'videos')
        pickle_files.append(    run_i3d(model_folder_name = model_folder_name, 
                                        video_name = 'videos',
                                        base_result_dir = FLAGS.base_result_dir,
                                        exp_name = FLAGS.exp_name)  )

    return pickle_files

def inference(embeddings: list):

    import os
    import logging
    logging.basicConfig(level=logging.INFO)
    logging.info('The video file is: {}, The embeddings file is : {}'.format(video_file, embeddings))

@kfp.dsl.pipeline(
    name="automl-image-inference-v2",
    pipeline_root=pipeline_root_path)
def pipeline(project_id: str, video_file: str):

    preprocess_step = comp.create_component_from_func(
        preprocess,
        base_image='gcr.io/{}/i3d-preprocess:latest'.format(project_id)
        )

    inference_step = comp.create_component_from_func(
        inference,
        base_image='gcr.io/deeplearning-platform-release/tf-gpu.1-15'
        )

    preprocess_op = (preprocess_step(video_file).
        add_node_selector_constraint('cloud.google.com/gke-accelerator', 'nvidia-tesla-k80').
        set_gpu_limit(1))
    inference_op = inference_step(video_file, preprocess_op.output)

compiler.Compiler().compile(pipeline_func=pipeline,
        package_path='inference_pipeline.json')
