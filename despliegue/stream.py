import urllib.request, json, time, uuid
from pyspark.sql import SparkSession, functions as F, types as T
spark=SparkSession.builder.appName('AulaAlertStreaming').config('spark.sql.shuffle.partitions','2').getOrCreate()
spark.sparkContext.setLogLevel('WARN')
schema=T.StructType([T.StructField('frame_id',T.StringType()),T.StructField('captured_at',T.TimestampType()),T.StructField('partition',T.IntegerType()),T.StructField('offset',T.LongType()),T.StructField('count',T.IntegerType()),T.StructField('predictions',T.StringType()),T.StructField('latency_ms',T.DoubleType()),T.StructField('processed_at',T.DoubleType())])
def infer(row):
    boundary=uuid.uuid4().hex
    body=(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="frame.jpg"\r\nContent-Type: image/jpeg\r\n\r\n'.encode()+bytes(row.value)+f'\r\n--{boundary}--\r\n'.encode())
    req=urllib.request.Request('http://api:8000/predict',data=body,headers={'Content-Type':f'multipart/form-data; boundary={boundary}'})
    with urllib.request.urlopen(req,timeout=60) as response: result=json.load(response)
    return (str(row.key),row.timestamp,row.partition,row.offset,len(result['detections']),json.dumps(result),float(result['inference_ms']),time.time())
def batch(df,batch_id):
    start=time.perf_counter()
    results=spark.createDataFrame(df.rdd.map(infer),schema).persist()
    try:
        n=results.count()
        if n:
            results.withColumn('date',F.to_date('captured_at')).write.mode('overwrite').partitionBy('date').parquet(f'/output/predictions/batch_{batch_id}')
            print(f'BATCH {batch_id}: {n} frames, {time.perf_counter()-start:.3f} s',flush=True)
    finally: results.unpersist()
source=spark.readStream.format('kafka').option('kafka.bootstrap.servers','kafka:9092').option('subscribe','aula.frames').option('startingOffsets','earliest').option('maxOffsetsPerTrigger',20).load().selectExpr('CAST(key AS STRING) AS key','value','timestamp','partition','offset')
query=source.writeStream.foreachBatch(batch).option('checkpointLocation','/output/checkpoint').trigger(processingTime='2 seconds').start()
query.awaitTermination()
