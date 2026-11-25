import json
import threading
from collections import OrderedDict
from datetime import datetime

import redis
from flask import Flask, request, g
from flask_restful import Api, Resource
from pymongo import MongoClient, ReturnDocument
from pymongo.errors import PyMongoError
from pybreaker import CircuitBreakerError
from circuit_breaker import mongo_call, get_circuit_state
from redis.exceptions import RedisError

# =========================================================
# 1. FLASK, MONGODB AND REDIS CONFIGURATION
# =========================================================

app = Flask(__name__)
api = Api(app)

# Docker Desktop on Windows: containers reach host services through this name.
MONGO_URI = "mongodb://mongodb:27017/"
DATABASE_NAME = "restapi_db"

client = MongoClient(
    MONGO_URI,
    serverSelectionTimeoutMS=5000,
    connectTimeoutMS=5000,
    socketTimeoutMS=5000,
    waitQueueTimeoutMS=5000,
)
db = client[DATABASE_NAME]

products_collection = db["products"]
customers_collection = db["customers"]
orders_collection = db["orders"]
counters_collection = db["counters"]

redis_client = redis.Redis(
    host="redis",
    port=6379,
    db=0,
    decode_responses=True,
    socket_connect_timeout=3,
    socket_timeout=3
)

CACHE_EXPIRATION = 300  # Redis TTL: 5 minutes

# LRU cache settings (per Flask application process)
LRU_CAPACITY = 100
LRU_EXPIRATION = 60  # seconds
lru_cache = OrderedDict()
lru_lock = threading.RLock()


def lru_get(cache_key):
    """Return a non-expired LRU entry and mark it as recently used."""
    with lru_lock:
        entry = lru_cache.get(cache_key)
        if entry is None:
            return None

        value, expires_at = entry
        if datetime.now().timestamp() >= expires_at:
            del lru_cache[cache_key]
            return None

        lru_cache.move_to_end(cache_key)
        return value


def lru_set(cache_key, value):
    """Insert/update an entry and evict the least recently used entry if full."""
    with lru_lock:
        lru_cache[cache_key] = (value, datetime.now().timestamp() + LRU_EXPIRATION)
        lru_cache.move_to_end(cache_key)

        while len(lru_cache) > LRU_CAPACITY:
            evicted_key, _ = lru_cache.popitem(last=False)
            print(f"LRU EVICTED: {evicted_key}")


def lru_invalidate(resource):
    """Remove all in-memory cache entries belonging to one resource."""
    with lru_lock:
        keys = [key for key in lru_cache if key.startswith(f"{resource}:")]
        for key in keys:
            del lru_cache[key]
        print(f"LRU INVALIDATED: {resource} ({len(keys)} entries)")


# =========================================================
# 2. DATABASE INITIALIZATION
# =========================================================

def initialize_database():
    """Check services, synchronize ID counters, and create indexes."""
    mongo_call(client.admin.command, "ping")
    print("MongoDB connected successfully!")

    redis_client.ping()
    print("Redis connected successfully!")

    counter_fields = [
        (products_collection, "pid"),
        (customers_collection, "cid"),
        (orders_collection, "oid"),
    ]

    for collection, field in counter_fields:
        last_record = mongo_call(
            collection.find_one,
            {field: {"$exists": True}},
            sort=[(field, -1)]
        )
        max_id = last_record[field] if last_record else 0

        mongo_call(
            counters_collection.update_one,
            {"_id": field},
            {"$max": {"seq": max_id}},
            upsert=True
        )

    # These indexes require existing IDs in each collection to be unique.
    mongo_call(products_collection.create_index, "pid", unique=True)
    mongo_call(customers_collection.create_index, "cid", unique=True)
    mongo_call(orders_collection.create_index, "oid", unique=True)

    print("Database initialization completed!")


# =========================================================
# 3. COMMON HELPERS
# =========================================================

def get_next_id(field):
    """Generate the next ID atomically in MongoDB."""
    counter = mongo_call(
        counters_collection.find_one_and_update,
        {"_id": field},
        {"$inc": {"seq": 1}},
        upsert=True,
        return_document=ReturnDocument.AFTER
    )
    return counter["seq"]


def get_data():
    """
    Read Postman Params and/or JSON Body.
    JSON values override query parameter values with the same key.
    """
    data = request.args.to_dict()
    json_data = request.get_json(silent=True)

    if isinstance(json_data, dict):
        data.update(json_data)

    return data


def get_integer(value):
    try:
        if value is None or isinstance(value, bool):
            return None
        value = str(value).strip()
        return int(value) if value else None
    except (ValueError, TypeError):
        return None


def valid_text(value):
    return isinstance(value, str) and bool(value.strip())


def clean_document(document):
    """Remove MongoDB's internal ObjectId from API output."""
    if document is None:
        return None
    result = dict(document)
    result.pop("_id", None)
    return result


def get_cached_data(cache_key, collection, query=None, sort_field=None):
    """
    Cache lookup order: LRU -> Redis -> MongoDB.
    Returns (data, cache_hit).
    """
    # Level 1: in-process LRU cache
    lru_data = lru_get(cache_key)
    if lru_data is not None:
        print(f"LRU CACHE HIT: {cache_key}")
        g.cache_status = "HIT"
        g.cache_level = "LRU"
        g.data_source = "LRU"
        return lru_data, True

    print(f"LRU CACHE MISS: {cache_key}")

    # Level 2: shared Redis cache
    try:
        cached_data = redis_client.get(cache_key)
        if cached_data is not None:
            result = json.loads(cached_data)
            lru_set(cache_key, result)
            print(f"REDIS CACHE HIT: {cache_key}")
            g.cache_status = "HIT"
            g.cache_level = "Redis"
            g.data_source = "Redis"
            return result, True
    except (RedisError, json.JSONDecodeError) as error:
        print(f"Redis read failed; continuing to MongoDB: {error}")

    # Level 3: MongoDB source of truth
    print(f"CACHE MISS (LRU + Redis): {cache_key}")
    g.cache_status = "MISS"
    g.cache_level = "NONE"
    g.data_source = "MongoDB"

    if query is not None:
        document = mongo_call(collection.find_one, query)
        result = clean_document(document)
    else:
        def fetch_documents():
            cursor = collection.find()
            if sort_field:
                cursor = cursor.sort(sort_field, 1)
            return [clean_document(document) for document in cursor]

        result = mongo_call(fetch_documents)

    # Populate both cache levels. Cache failures must not fail the API request.
    lru_set(cache_key, result)
    try:
        redis_client.set(cache_key, json.dumps(result), ex=CACHE_EXPIRATION)
    except RedisError as error:
        print(f"Redis write failed; response served from MongoDB/LRU: {error}")

    return result, False


def invalidate_cache(resource):
    """Invalidate both LRU and Redis entries for a resource after a write."""
    lru_invalidate(resource)
    try:
        keys = list(redis_client.scan_iter(match=f"{resource}:*"))
        if keys:
            redis_client.delete(*keys)
        print(f"REDIS CACHE INVALIDATED: {resource} ({len(keys)} entries)")
        g.cache_invalidated = True
    except RedisError as error:
        # Invalidate LRU even if Redis is unavailable.
        print(f"Redis invalidation failed for {resource}: {error}")
        g.cache_invalidated = False


@app.after_request
def add_cache_headers(response):
    """Expose cache behaviour in Postman response headers."""
    cache_status = getattr(g, "cache_status", "BYPASS")
    data_source = getattr(g, "data_source", "MongoDB")

    response.headers["X-Cache"] = cache_status
    response.headers["X-Data-Source"] = data_source
    response.headers["X-Cache-Level"] = getattr(g, "cache_level", "BYPASS")
    response.headers["X-Circuit-Breaker"] = get_circuit_state()

    if hasattr(g, "cache_invalidated"):
        response.headers["X-Cache-Invalidated"] = str(g.cache_invalidated).lower()

    return response


def database_error_response(error):
    print("MongoDB Error:", repr(error))
    return {
        "message": "Database operation failed",
        "error": "Unable to communicate with MongoDB"
    }, 503


# =========================================================
# 4. ERROR HANDLING
# =========================================================

@app.errorhandler(CircuitBreakerError)
def handle_open_circuit(error):
    print("Circuit breaker blocked MongoDB request:", repr(error))
    return {
        "message": "Service temporarily unavailable",
        "error": "MongoDB circuit breaker is OPEN. Please retry after recovery timeout."
    }, 503


@app.errorhandler(PyMongoError)
def handle_database_error(error):
    return database_error_response(error)


# =========================================================
# 5. HOME API
# =========================================================

@app.route("/", methods=["GET"])
def home():
    return {
        "message": "REST API is running successfully",
        "database": DATABASE_NAME,
        "cache": "LRU + Redis (two-level caching)",
        "fault_tolerance": "Retry + Timeout + Circuit Breaker",
        "endpoints": {
            "products": "/products",
            "customers": "/customers",
            "orders": "/orders"
        }
    }, 200


# =========================================================
# 6. PRODUCTS CRUD WITH REDIS CACHING
# =========================================================

class Product(Resource):

    # GET /products
    # GET /products?pid=1
    def get(self):
        pid_value = request.args.get("pid")

        if pid_value is None:
            products, _ = get_cached_data(
                "products:all",
                products_collection,
                sort_field="pid"
            )
            return products, 200

        pid = get_integer(pid_value)
        if pid is None or pid <= 0:
            return {"message": "Valid positive pid is required"}, 400

        product, _ = get_cached_data(
            f"products:pid:{pid}",
            products_collection,
            {"pid": pid}
        )

        if product is not None:
            return product, 200
        return {"message": "Product not found"}, 404

    # POST /products?pname=Mouse&price=500
    def post(self):
        data = get_data()
        pname = data.get("pname")
        price = get_integer(data.get("price"))

        if not valid_text(pname):
            return {"message": "pname is required"}, 400
        if price is None or price < 0:
            return {"message": "price must be a valid non-negative integer"}, 400

        new_product = {
            "pid": get_next_id("pid"),
            "pname": pname.strip(),
            "price": price
        }

        mongo_call(products_collection.insert_one, new_product)
        invalidate_cache("products")
        return clean_document(new_product), 201

    # PUT /products?pid=1&pname=Updated&price=1000
    def put(self):
        data = get_data()
        pid = get_integer(data.get("pid"))

        if pid is None or pid <= 0:
            return {"message": "Valid positive pid is required"}, 400

        update_data = {}

        if "pname" in data:
            if not valid_text(data["pname"]):
                return {"message": "pname cannot be empty"}, 400
            update_data["pname"] = data["pname"].strip()

        if "price" in data:
            price = get_integer(data["price"])
            if price is None or price < 0:
                return {"message": "price must be a valid non-negative integer"}, 400
            update_data["price"] = price

        if not update_data:
            return {"message": "At least pname or price is required"}, 400

        result = mongo_call(
            products_collection.update_one,
            {"pid": pid},
            {"$set": update_data}
        )

        if result.matched_count == 0:
            return {"message": "Product not found"}, 404

        invalidate_cache("products")
        updated_product = mongo_call(products_collection.find_one, {"pid": pid})
        return clean_document(updated_product), 200

    # DELETE /products?pid=1
    def delete(self):
        pid = get_integer(request.args.get("pid"))
        if pid is None or pid <= 0:
            return {"message": "Valid positive pid is required"}, 400

        result = mongo_call(products_collection.delete_one, {"pid": pid})
        if result.deleted_count:
            invalidate_cache("products")
            return {"message": "Product deleted successfully"}, 200

        return {"message": "Product not found"}, 404


# =========================================================
# 7. CUSTOMERS CRUD WITH REDIS CACHING
# =========================================================

class Customer(Resource):

    # GET /customers
    # GET /customers?cid=1
    def get(self):
        cid_value = request.args.get("cid")

        if cid_value is None:
            customers, _ = get_cached_data(
                "customers:all",
                customers_collection,
                sort_field="cid"
            )
            return customers, 200

        cid = get_integer(cid_value)
        if cid is None or cid <= 0:
            return {"message": "Valid positive cid is required"}, 400

        customer, _ = get_cached_data(
            f"customers:cid:{cid}",
            customers_collection,
            {"cid": cid}
        )

        if customer is not None:
            return customer, 200
        return {"message": "Customer not found"}, 404

    # POST /customers?cname=Alice
    def post(self):
        data = get_data()
        cname = data.get("cname")

        if not valid_text(cname):
            return {"message": "cname is required"}, 400

        new_customer = {
            "cid": get_next_id("cid"),
            "cname": cname.strip()
        }

        mongo_call(customers_collection.insert_one, new_customer)
        invalidate_cache("customers")
        return clean_document(new_customer), 201

    # PUT /customers?cid=1&cname=UpdatedName
    def put(self):
        data = get_data()
        cid = get_integer(data.get("cid"))
        cname = data.get("cname")

        if cid is None or cid <= 0:
            return {"message": "Valid positive cid is required"}, 400
        if not valid_text(cname):
            return {"message": "cname is required"}, 400

        result = mongo_call(
            customers_collection.update_one,
            {"cid": cid},
            {"$set": {"cname": cname.strip()}}
        )

        if result.matched_count == 0:
            return {"message": "Customer not found"}, 404

        invalidate_cache("customers")
        updated_customer = mongo_call(customers_collection.find_one, {"cid": cid})
        return clean_document(updated_customer), 200

    # DELETE /customers?cid=1
    def delete(self):
        cid = get_integer(request.args.get("cid"))
        if cid is None or cid <= 0:
            return {"message": "Valid positive cid is required"}, 400

        result = mongo_call(customers_collection.delete_one, {"cid": cid})
        if result.deleted_count:
            invalidate_cache("customers")
            return {"message": "Customer deleted successfully"}, 200

        return {"message": "Customer not found"}, 404


# =========================================================
# 8. ORDERS CRUD WITH REDIS CACHING
# =========================================================

class Order(Resource):

    # GET /orders
    # GET /orders?oid=1
    def get(self):
        oid_value = request.args.get("oid")

        if oid_value is None:
            orders, _ = get_cached_data(
                "orders:all",
                orders_collection,
                sort_field="oid"
            )
            return orders, 200

        oid = get_integer(oid_value)
        if oid is None or oid <= 0:
            return {"message": "Valid positive oid is required"}, 400

        order, _ = get_cached_data(
            f"orders:oid:{oid}",
            orders_collection,
            {"oid": oid}
        )

        if order is not None:
            return order, 200
        return {"message": "Order not found"}, 404

    # POST /orders?pid=1&cid=2&order_date=2026-11-17
    def post(self):
        data = get_data()
        pid = get_integer(data.get("pid"))
        cid = get_integer(data.get("cid"))
        order_date = data.get("order_date")

        if pid is None or pid <= 0:
            return {"message": "Valid positive pid is required"}, 400
        if cid is None or cid <= 0:
            return {"message": "Valid positive cid is required"}, 400
        if not valid_text(order_date):
            return {"message": "order_date is required (YYYY-MM-DD)"}, 400

        try:
            datetime.strptime(order_date.strip(), "%Y-%m-%d")
        except ValueError:
            return {"message": "order_date must use YYYY-MM-DD format"}, 400

        if not mongo_call(products_collection.find_one, {"pid": pid}, {"_id": 1}):
            return {"message": "Referenced product does not exist"}, 400
        if not mongo_call(customers_collection.find_one, {"cid": cid}, {"_id": 1}):
            return {"message": "Referenced customer does not exist"}, 400

        new_order = {
            "oid": get_next_id("oid"),
            "pid": pid,
            "cid": cid,
            "order_date": order_date.strip()
        }

        mongo_call(orders_collection.insert_one, new_order)
        invalidate_cache("orders")
        return clean_document(new_order), 201

    # PUT /orders?oid=1&pid=2&cid=3&order_date=2026-11-17
    def put(self):
        data = get_data()
        oid = get_integer(data.get("oid"))

        if oid is None or oid <= 0:
            return {"message": "Valid positive oid is required"}, 400

        update_data = {}

        if "pid" in data:
            pid = get_integer(data.get("pid"))
            if pid is None or pid <= 0:
                return {"message": "Valid positive pid is required"}, 400
            if not mongo_call(products_collection.find_one, {"pid": pid}, {"_id": 1}):
                return {"message": "Referenced product does not exist"}, 400
            update_data["pid"] = pid

        if "cid" in data:
            cid = get_integer(data.get("cid"))
            if cid is None or cid <= 0:
                return {"message": "Valid positive cid is required"}, 400
            if not mongo_call(customers_collection.find_one, {"cid": cid}, {"_id": 1}):
                return {"message": "Referenced customer does not exist"}, 400
            update_data["cid"] = cid

        if "order_date" in data:
            order_date = data["order_date"]
            if not valid_text(order_date):
                return {"message": "order_date must use YYYY-MM-DD format"}, 400
            try:
                datetime.strptime(order_date.strip(), "%Y-%m-%d")
            except ValueError:
                return {"message": "order_date must use YYYY-MM-DD format"}, 400
            update_data["order_date"] = order_date.strip()

        if not update_data:
            return {
                "message": "At least one field (pid, cid, order_date) is required"
            }, 400

        result = mongo_call(
            orders_collection.update_one,
            {"oid": oid},
            {"$set": update_data}
        )

        if result.matched_count == 0:
            return {"message": "Order not found"}, 404

        invalidate_cache("orders")
        updated_order = mongo_call(orders_collection.find_one, {"oid": oid})
        return clean_document(updated_order), 200

    # DELETE /orders?oid=1
    def delete(self):
        oid = get_integer(request.args.get("oid"))
        if oid is None or oid <= 0:
            return {"message": "Valid positive oid is required"}, 400

        result = mongo_call(orders_collection.delete_one, {"oid": oid})
        if result.deleted_count:
            invalidate_cache("orders")
            return {"message": "Order deleted successfully"}, 200

        return {"message": "Order not found"}, 404


# =========================================================
# 9. API ROUTES
# =========================================================

api.add_resource(Product, "/products")
api.add_resource(Customer, "/customers")
api.add_resource(Order, "/orders")


# =========================================================
# 10. START APPLICATION
# =========================================================

if __name__ == "__main__":
    try:
        initialize_database()
        app.run(host="0.0.0.0", port=5000, debug=False)
    except (PyMongoError, RedisError, CircuitBreakerError) as error:
        print("Unable to initialize database/cache services:", repr(error))
        raise SystemExit(1)

