"""CLI envelope printers shared by command runners."""

import json


def _emit_serve_result(result, as_json, human=None):
    if as_json:
        print(json.dumps(result.to_dict(), indent=2))
    elif human:
        print(human)
    elif result.status == "ok":
        print(json.dumps(result.to_dict()["data"], indent=2))
    else:
        payload = result.to_dict()["error"]
        print("{0} failed [{1}]: {2}\nremediation: {3}".format(
            result.operation, payload["code"], payload["message"], payload["remediation"]
        ))
        if result.data.get('existing_services'):
            print(json.dumps(result.data['existing_services'], indent=2))
    return 0 if result.status == "ok" else 2


def _receipt_data(receipt):
    value = receipt.to_dict()
    value["receipt_path"] = receipt.receipt_path
    return value
