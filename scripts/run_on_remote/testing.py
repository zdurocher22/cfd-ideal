import shlex  # needed for inputting certain characters (~) into bash script
import subprocess

def run_remote(command, 
               host="zdurocher@txe1-login.mit.edu",
               workdir="/home/gridsan/zdurocher/cfd_dployed/cases/first_test_viscous_c3"):
    
    remote_cmd = f"cd {shlex.quote(workdir)} && {command}"  # combine 
    result = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no", host, remote_cmd],
        text=True,
        capture_output=True
    )

    # ============ output info and diagnostics =============
    print(f"Command: {command}")
    print(f"Return code: {result.returncode}")

    if result.stdout:
        print("STDOUT:")
        print(result.stdout)

    # if result.stderr:
    #     print("STDERR:")
    #     print(result.stderr)

    return result.returncode

if __name__ == "__main__":
    # examples of running commands on supercloud
    run_remote("pwd")
    run_remote("chmod +x run_prepar.sh")
    run_remote("ls")