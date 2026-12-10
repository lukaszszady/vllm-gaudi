import subprocess
import json
import sys
import urllib.parse

def launch_build(job, params):
    """
    Safely launches a Jenkins build by building an argv array and asserting 
    that parameters are present and correctly set before execution.
    """
    # 1. Construct the argv list
    argv = ["python3", "/Users/lszady/github/agents-hq/projects/tools/jenkins.py", "build", job]
    
    # We sort keys for consistency and debugging
    for k, v in sorted(params.items()):
        val = str(v).lower() if isinstance(v, bool) else str(v)
        # Note: jenkins.py expects -p NAME=VALUE. 
        # We pass them as individual elements to subprocess.run to avoid shell quoting issues.
        argv.append(f"-p {k}={val}")

    # 2. Safety Assertions
    # Rule: Every build must be unofficial and have high priority quota
    assert params.get('unofficial_execution') == 'true', f"FAILED: unofficial_execution must be 'true', got {params.get('unofficial_execution')}"
    assert params.get('job_scenario') and 'unofficial' in params.get('job_scenario', ''), f"FAILED: job_scenario must be ..._unofficial, got {params.get('job_scenario')}"
    assert params.get('k8s_priority_quota') == 'high', f"FAILED: k8s_priority_quota must be 'high', got {params.get('k8s_priority_quota')}"
    
    # Rule: Never call build with partial/missing params. 
    # Typical gdn-qa jobs have ~60 parameters.
    assert len(params) >= 10, f"FAILED: too few parameters ({len(params)}), might be a partial-params probe"

    print(f"Safety check passed. Launching build for {job} with {len(params)} parameters.")
    
    # 3. Execution
    res = subprocess.run(argv, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"Jenkins build command failed: {res.stderr}")
        return None
    
    print(res.stdout)
    return res.stdout

if __name__ == "__main__":
    # This script is intended to be imported or called with specific params.
    # Example usage in a task script:
    # from safe_jenkins_launcher import launch_build
    # launch_build("my/job", {"tag_name": "test", "unofficial_execution": "true", ...})
    print("Safe launcher module loaded.")
