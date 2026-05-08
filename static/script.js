function previewImage(){

    let input = document.getElementById("imageInput");
    let preview = document.getElementById("preview");

    let file = input.files[0];

    if(file){

        preview.src = URL.createObjectURL(file);

        let formData = new FormData();
        formData.append("image", file);

        fetch("/analyze", {
            method: "POST",
            body: formData
        })
        .then(res => res.json())
        .then(data => {

            document.getElementById("mean").innerText = data.mean;
            document.getElementById("entropy").innerText = data.entropy;
            document.getElementById("size").innerText = data.size + " cm";
            document.getElementById("diagnosis").innerText = data.diagnosis;

        })
        .catch(err => console.log(err));
    }
}